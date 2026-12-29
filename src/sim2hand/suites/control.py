"""Record, replay and inspect four DeepMind Control Suite tasks.

python -m pip install ".[mujoco]" "dm-control==1.0.50"
python examples/mujoco/control.py --task ball_in_cup-catch --out runs/cup
"""

from contextlib import closing
from importlib.metadata import version
from pathlib import Path

from dm_control import suite
import h5py
import mujoco as mj
from mujoco.rollout import rollout
import numpy as np

from sim2hand.adapters.dm_control import record_env
from sim2hand.mj import replay
from . import validate
from ._common import finish

# Episode seconds, recording rate, path target.
CUP, SPIN, RUN, SWIM = "ball_in_cup-catch", "finger-spin", "cheetah-run", "fish-swim"
TASKS = {
    CUP: (2.0, 50, ("body", "ball")),
    SPIN: (2.4, 50, ("site", "tip")),
    RUN: (3.0, 50, ("body", "ffoot")),
    SWIM: (9.6, 25, ("body", "torso")),
}


def load(task, seed):
    domain, name = task.split("-")
    return suite.load(
        domain, name, task_kwargs={"random": seed, "time_limit": TASKS[task][0]}
    )


def cameras(task, width):
    """World views for the bench, tracking views for long paths."""

    def view(name, eye, center, focal, parent="world", up=(0, 0, 1)):
        return dict(
            id=name,
            parent=parent,
            offset=eye,
            look_at=center,
            up=list(up),
            fx_px=focal * width,
            resolution=[width, width * 3 // 4],
            projection="pinhole",
            consumers=["training"],
            mode="deferred",
        )

    def follow(name, parent, zoom, aim=(0, 0)):
        return view(name, [0, 0, 0], [*aim, -1], zoom, "camera_" + parent, (0, 1, 0))

    if task == RUN:
        return [
            follow("side", "side", 1.23, (0, -0.06)),
            follow("back", "back", 0.86, (-0.16, -0.105)),
        ]
    if task == SWIM:
        return [
            view(
                "reef",
                [0, 0, 0.15],
                [0.11, 0.057, -1],
                0.63,
                "camera_tracking_y",
                (0, 1, 0),
            ),
            follow("above", "tracking_top", 1.57, (0.037, -0.044)),
        ]
    if task == SPIN:
        return [
            view("front", [0.04, -1, 0.45], [0.04, 0, 0.43], 0.94),
            view("oblique", [0.55, -0.83, 0.69], [0.04, 0, 0.44], 1),
        ]
    return [
        view("front", [0, -1.15, 0.51], [0, 0, 0.50], 1.29),
        view("oblique", [0.75, -0.95, 0.80], [0, 0, 0.50], 1.36),
    ]


class Planner:
    """Sample bounded motor commands in scratch data. No neural policy or viewer."""

    def __init__(self, env, batch):
        self.env = env
        self.model = env.physics.model.ptr
        self.data = [mj.MjData(self.model) for _ in range(2)]
        self.skip = round(env.control_timestep() / self.model.opt.timestep)
        self.rng = np.random.default_rng(19)
        self.batch = batch

    def best(self, mean, repeat, score, iterations, *, hold=None):
        """Refit the proposal to the best eighth of each batch of rollouts."""
        m = self.model
        state = mj.mjtState.mjSTATE_FULLPHYSICS
        start = np.empty(mj.mj_stateSize(m, state))
        mj.mj_getState(m, self.env.physics.data.ptr, start, state)
        spread = np.full_like(mean, 0.8)
        best = mean
        for _ in range(iterations):
            u = self.rng.normal(mean, spread, (self.batch, *mean.shape)).clip(-1, 1)
            u[0] = best
            actions = np.repeat(u, repeat, axis=1)
            if hold is not None:
                rest = np.broadcast_to(hold, (self.batch, 20, m.nu))
                actions = np.concatenate((actions, rest), axis=1)
            predicted, _ = rollout(
                m, self.data, start, control=np.repeat(actions, self.skip, axis=1)
            )
            # Each row is [time, position, velocity] after a physics step.
            cost = score(predicted[:, self.skip - 1 :: self.skip, 1:])
            elite = np.argsort(cost)[: self.batch // 8]
            best = u[elite[0]]
            if hold is not None and cost[elite[0]] < -0.09:
                break
            mean = u[elite].mean(axis=0)
            spread = np.maximum(0.12, 0.16 * spread + 0.84 * u[elite].std(axis=0))
        return best


def catch(env):
    planner = Planner(env, 96)
    m = planner.model
    # Support the combined weight once the ball is in the cup.
    rest = [0, m.body_mass.sum() * 9.81 / m.actuator_gear[1, 0]]
    target_height = (
        m.body("cup").pos[2] + m.site("target").pos[2] - m.body("ball").pos[2]
    )

    def score(state):
        x, z, bx, bz = state[:, :, :4].transpose(2, 0, 1)
        dx, dz = abs(x - bx), bz - target_height - z
        inside = (dx < 0.024) & (abs(dz) < 0.024)
        dist = np.hypot(dx, dz)
        above = np.hypot(dx, np.maximum(0, 0.095 - dz))
        return (
            dist[:, -20:].mean(1)
            + 0.5 * dist[:, -1]
            + 0.6 * above.min(1)
            - 0.25 * inside[:, -20:].mean(1)
            + 0.35 * np.maximum(0, 0.13 - bz.min(1))
        )

    pulse = planner.best(np.tile(rest, (10, 1)), 5, score, 8, hold=rest)
    yield from np.repeat(pulse, 5, axis=0)
    yield from np.tile(rest, (50, 1))


def spin(env):
    def score(state):
        a, b, _, _, _, velocity = state.transpose(2, 0, 1)
        speed = -velocity
        limits = np.maximum(0, abs(a) - 1.86) + np.maximum(0, abs(b) - 1.86)
        reward = 0.2 * speed + 0.42 * np.clip(speed, 0, 15) + 3.5 * (speed >= 15)
        return (12 * limits - reward).mean(1) - 0.7 * np.clip(speed[:, -1], 0, 15)

    planner = Planner(env, 56)
    mean = np.zeros((10, 2))
    for _ in range(10):
        best = planner.best(mean, 3, score, 4)
        yield from np.repeat(best[:4], 3, axis=0)
        mean = np.roll(best, -4, axis=0)


def swim(env):
    planner = Planner(env, 36)
    goal = planner.model.geom("target").pos
    arm = planner.model.geom("mouth").pos[1]

    def score(state):
        x, y, z, w, a, b, c = state[:, :, :7].transpose(2, 0, 1)
        # Rotate local +Y into the world for the mouth. Keep local +Z upright.
        ux, uy, uz = 2 * (a * b - w * c), 1 - 2 * (a * a + c * c), 2 * (b * c + w * a)
        up = 1 - 2 * (a * a + b * b)
        dx, dy, dz = goal[0] - x, goal[1] - y, goal[2] - z
        dist = np.sqrt(
            (dx - arm * ux) ** 2 + (dy - arm * uy) ** 2 + (dz - arm * uz) ** 2
        )
        align = np.sqrt(dx**2 + dy**2 + dz**2) - dx * ux - dy * uy - dz * uz
        loss = dist + 0.09 * align + 0.012 * (1 - up) + 4 * np.maximum(0, 0.067 - z)
        return (
            0.2 * loss.mean(1)
            + loss[:, -9:].mean(1)
            + 0.75 * np.maximum(0, 0.058 - z.min(1))
        )

    mean = np.zeros((6, 5))
    for _ in range(20):
        best = planner.best(mean, 6, score, 3)
        yield from np.repeat(best[:2], 6, axis=0)
        mean = np.roll(best, -2, axis=0)


def run_gait(env):
    """A periodic six-motor gait, in actuator order from back thigh to front foot."""
    sine = np.array([0.1309, 1.0546, 0.5914, 0.3592, -2.5374, -0.6967])
    cosine = np.array([2.6349, 0.1927, 1.1534, 0.8674, 1.5597, 1.7095])
    bias = np.array([0.1916, 0.2662, -0.4876, -0.0188, 0.2512, -0.3709])
    for k in range(300):
        phase = 40.17 * k * env.control_timestep()
        yield np.clip(bias + sine * np.sin(phase) + cosine * np.cos(phase), -1, 1)


POLICIES = {CUP: catch, SPIN: spin, RUN: run_gait, SWIM: swim}


def collect(env, policy):
    """N commands and rewards, N+1 observations and step types, including reset."""
    step = env.reset()
    records = {
        "step_type": [int(step.step_type)],
        "action": [],
        "reward": [],
        "discount": [],
    }
    for key, value in step.observation.items():
        records["obs_" + key] = [np.array(value, copy=True)]
    for command in policy(env):
        step = env.step(command)
        records["action"].append(command.copy())
        records["reward"].append(step.reward)
        records["discount"].append(step.discount)
        records["step_type"].append(int(step.step_type))
        for key, value in step.observation.items():
            records["obs_" + key].append(np.array(value, copy=True))
        if step.last():
            break
    if not step.last():
        raise RuntimeError("The controller ended before the episode's time limit")
    return {key: np.stack(values) for key, values in records.items()}


def verify(task, seed, out):
    """Replay the saved commands in a fresh task, including the randomized reset."""
    with (
        closing(load(task, seed)) as env,
        h5py.File(out / "state/trajectory.hdf5", "r") as f,
        np.load(out / "transitions.npz", allow_pickle=False) as archive,
    ):
        rows = dict(archive)
        commands = f["commands"]
        np.testing.assert_equal(commands["action"][:], rows["action"])
        step = env.reset()
        for k in range(len(rows["action"]) + 1):
            if k:
                step = env.step(rows["action"][k - 1])
                np.testing.assert_equal(step.reward, rows["reward"][k - 1])
                np.testing.assert_equal(step.discount, rows["discount"][k - 1])
                np.testing.assert_equal(
                    env.physics.data.qpos, commands["post_q"][k - 1]
                )
                np.testing.assert_equal(env.physics.data.time, commands["time"][k - 1])
            np.testing.assert_equal(int(step.step_type), rows["step_type"][k])
            for key, value in step.observation.items():
                np.testing.assert_equal(value, rows["obs_" + key][k])


def run(
    task, out, *, seed=1, width=320, images=True, cameras_to_render=None, pages=None
):
    validate(task, seed=seed, width=width, images=images, cameras=cameras_to_render)
    if task not in TASKS:
        raise ValueError(f"Choose an environment from {list(TASKS)}")
    out = Path(out)
    state = out / "state"
    _, rate, _ = TASKS[task]
    with closing(load(task, seed)) as env:
        views = cameras(task, width)
        out.mkdir(parents=True, exist_ok=False)
        with record_env(
            env, state, _example=(seed, width), record_hz=rate, cameras=views, task=task
        ) as trial:
            rows = collect(trial, POLICIES[task])
        model = env.physics.model.ptr
        np.savez_compressed(out / "transitions.npz", **rows)
        verify(task, seed, out)
        check = replay(state, out / "replay", model=model, mode="action")["result"]
        if not check["passed"]:
            raise RuntimeError("MuJoCo action replay diverged")
        result = dict(
            task=task,
            seed=seed,
            dm_control=version("dm-control"),
            mujoco=mj.__version__,
            record_hz=rate,
            controls=check["commands"],
            cameras=[v["id"] for v in views],
            max_abs_qpos_error=check["max_abs_qpos_error"],
            episode_return=float(rows["reward"].sum()),
            peak_reward=float(rows["reward"].max()),
        )
        return finish(
            out, result, model, images=images, names=cameras_to_render, pages=pages
        )
