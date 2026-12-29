"""Capture Gymnasium observations, rewards and replayable MuJoCo state together."""

from math import acos, atan2, pi
from pathlib import Path

import gymnasium as gym
import mujoco as mj
import numpy as np

from sim2hand.adapters.gymnasium import record_env
from sim2hand.mj import replay
from sim2hand.mj.registry import camera_specs
from . import validate
from ._common import finish

# Episodes, maximum controls per episode, state samples per second.
TASKS = {
    "Reacher-v5": (4, 50, 50),
    "InvertedDoublePendulum-v5": (1, 100, 20),
    "Swimmer-v5": (1, 125, 25),
}


def cameras(task, model, width):
    """Frame each environment with two views, without editing the installed XML."""
    default = camera_specs(model, width)[0]

    def view(name, eye, center, focal, up=(0, 0, 1)):
        return dict(
            id=name,
            parent="world",
            offset=eye,
            look_at=center,
            up=list(up),
            fx_px=focal * width,
            resolution=[width, width * 3 // 4],
            projection="pinhole",
            consumers=["training"],
            mode="deferred",
        )

    if task == "Reacher-v5":
        return [
            view("top", [0, 0, 0.82], [0, 0, 0.01], 1.19, (0, 1, 0)),
            view("detail", [0.29, -0.57, 0.54], [0, 0, 0.01], 1.13),
        ]
    if task == "InvertedDoublePendulum-v5":
        return [
            view("front", [0, -2.94, 0.58], [0, 0, 0.58], 1.32),
            view("detail", [1.24, -1.8, 1.26], [0, 0, 0.87], 1.42),
        ]
    return [
        view("overview", [0.55, 0, 6.2], [0.55, 0, 0], 1.13, (0, 1, 0)),
        default,  # Gymnasium's trackcom camera follows the swimmer.
    ]


def reach(q, v, t, start):
    """Track a minimum-jerk joint trajectory to a two-link IK solution."""
    x, y = q[2:]
    a, b = 0.1, 0.11
    elbow = acos(np.clip((x * x + y * y - a * a - b * b) / (2 * a * b), -1, 1))
    options = []
    for angle in (elbow, -elbow):
        shoulder = atan2(y, x) - atan2(b * np.sin(angle), a + b * np.cos(angle))
        options.append([(shoulder + pi) % (2 * pi) - pi, angle])
    goal = np.array(min(options, key=lambda g: abs(g[0])))
    duration = 0.68
    s = min(t / duration, 1)
    alpha = s**3 * (10 - 15 * s + 6 * s * s)
    speed = 30 * s * s * (1 - s) ** 2 / duration
    position = start + (goal - start) * alpha
    velocity = (goal - start) * speed
    return 1.45 * (position - q[:2]) + 0.156 * (velocity - v[:2])


def balance_gain(model, skip):
    """Compute a discrete LQR gain around upright with a scratch simulator."""

    def advance(x):
        data = mj.MjData(model)
        data.qpos[:], data.qvel[:], data.ctrl[:] = x[:3], x[3:6], x[6:]
        mj.mj_step(model, data, nstep=skip)
        return np.r_[data.qpos, data.qvel]

    basis = np.eye(7) * 1e-6
    jacobian = np.column_stack([(advance(x) - advance(-x)) / (2e-6) for x in basis])
    A, B = jacobian[:, :6], jacobian[:, 6:]
    Q = np.diag([15, 100, 100, 1, 1, 1])
    P = Q
    for _ in range(220):
        gain = np.linalg.solve(6 + B.T @ P @ B, B.T @ P @ A)
        P = Q + A.T @ P @ (A - B @ gain)
    return gain


def policy(task, base):
    if task == "Reacher-v5":
        start = np.zeros(2)

        def move(q, v, t):
            if t == 0:
                start[:] = q[:2]
            return reach(q, v, t, start)

        return move
    if task == "Swimmer-v5":
        return lambda q, v, t: np.sin(3 * t + np.array([0, -0.5]))
    gain = balance_gain(base.model, base.frame_skip)

    def balance(q, v, t):
        state = np.r_[q, v]
        state[0] -= 0.62 * np.sin(2 * pi * min(t / 3.65, 1)) ** 3
        return -gain @ state

    return balance


def rollout(env, task, controller, seed):
    """Keep Gymnasium's pre/post observation pairs at the original control rate."""
    episodes, steps, _ = TASKS[task]
    base = env.unwrapped
    rows, goals = [], []
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode)
        positions = [base.data.qpos.copy()]
        for k in range(steps):
            d = base.data
            raw = controller(d.qpos.copy(), d.qvel.copy(), k * base.dt)
            action = np.clip(raw, env.action_space.low, env.action_space.high).astype(
                env.action_space.dtype
            )
            previous = obs.copy()
            obs, reward, terminated, truncated, _ = env.step(action)
            rows.append(
                (
                    episode,
                    k,
                    previous,
                    action.copy(),
                    reward,
                    obs.copy(),
                    terminated,
                    truncated,
                )
            )
            positions.append(d.qpos.copy())
            if terminated or truncated:
                break
        q = np.array(positions)
        if task == "Reacher-v5":
            error = float(np.linalg.norm(obs[-2:]))
            goal = dict(distance_m=error, reached=error < 0.01)
        elif task == "Swimmer-v5":
            distance = float(q[-1, 0] - q[0, 0])
            goal = dict(forward_m=distance, reached=distance > 0.6)
        else:
            travel = float(np.ptp(q[:, 0]))
            peak = float(np.abs(q[-10:, 1:]).max())
            goal = dict(
                cart_range_m=travel,
                final_peak_rad=peak,
                reached=not terminated
                and k + 1 == steps
                and travel > 0.4
                and peak < 0.04,
            )
        goals.append(dict(seed=seed + episode, controls=k + 1, **goal))
    keys = (
        "episode",
        "step",
        "observation",
        "action",
        "reward",
        "next_observation",
        "terminated",
        "truncated",
    )
    return {key: np.asarray(values) for key, values in zip(keys, zip(*rows))}, goals


def run(
    task, out, *, seed=1, width=320, images=True, cameras_to_render=None, pages=None
):
    validate(task, seed=seed, width=width, images=images, cameras=cameras_to_render)
    if task not in TASKS:
        raise ValueError(f"Choose an environment from {list(TASKS)}")
    out = Path(out)
    state = out / "state"
    with gym.make(task) as env:
        base = env.unwrapped
        views = cameras(task, base.model, width)
        controller = policy(task, base)
        out.mkdir(parents=True, exist_ok=False)
        with record_env(
            env, state, _example=(seed, width), cameras=views, record_hz=TASKS[task][2]
        ) as logged:
            transitions, goals = rollout(logged, task, controller, seed)
        np.savez_compressed(out / "transitions.npz", **transitions)
        # Supply the trusted model directly. Nothing in the dataset loads a script.
        checks = {
            mode: replay(state, out / "replay", model=base.model, mode=mode)["result"]
            for mode in ("action", "state")
        }
        if not all(check["passed"] for check in checks.values()):
            raise RuntimeError("Replay diverged. Inspect the per-mode reports")
        result = dict(
            task=task,
            seed=seed,
            gymnasium=gym.__version__,
            mujoco=mj.__version__,
            episodes=goals,
            controls=len(transitions["step"]),
            record_hz=TASKS[task][2],
            cameras=[v["id"] for v in views],
            max_abs_qpos_error=checks["action"]["max_abs_qpos_error"],
            reached=all(g["reached"] for g in goals),
        )
        return finish(
            out, result, base.model, images=images, names=cameras_to_render, pages=pages
        )
