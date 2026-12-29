"""Record goal-conditioned Gymnasium-Robotics tasks and check a fresh rollout.

Run from the repository root with Python 3.11+:
    python -m pip install ".[mujoco]" "gymnasium-robotics==1.4.3"
    python examples/mujoco/robotics.py --task FetchPickAndPlace-v4 --out runs/fetch
"""

from itertools import product
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import h5py
import mujoco as mj
import numpy as np

from sim2hand.adapters.gymnasium import record_env
from sim2hand.mj import replay
from . import validate
from ._common import finish

gym.register_envs(gymnasium_robotics)

REACH = "FetchReach-v4"
PICK = "FetchPickAndPlace-v4"
PUSH = "FetchPush-v4"
SLIDE = "FetchSlide-v4"
HAND = "HandReach-v3"
TASKS = (PICK, HAND, SLIDE, PUSH, REACH)
STEPS = 50
GOALS = ("observation", "achieved_goal", "desired_goal")


def cameras(task, width):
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

    if task == HAND:
        return [
            view("palm", [0.815, 0.642, 0.44], [1.012, 0.895, 0.145], 1.28),
            view("tips", [1.06, 0.595, 0.274], [1.01, 0.839, 0.15], 1.45),
        ]
    if task == SLIDE:
        return [
            view("side", [1.62, -0.87, 1.27], [1.19, 0.75, 0.49], 1.36),
            view("top", [1.2, 0.75, 1.92], [1.2, 0.75, 0.4], 1.55, (0, 1, 0)),
        ]
    if task == PUSH:
        return [
            view("table", [1.17, 1.78, 1.08], [1.35, 0.74, 0.47], 1.59),
            view("edge", [2.30, 0.82, 0.745], [1.38, 0.74, 0.48], 1.38),
        ]
    if task == REACH:
        return [
            view("front", [2.17, 1.53, 1.31], [1.14, 0.741, 0.7], 1.035),
            view("detail", [1.71, 0.076, 0.91], [1.33, 0.75, 0.52], 1.31),
        ]
    return [
        view("front", [2.52, -0.54, 1.3], [1.08, 0.76, 0.67], 1.42),
        view("detail", [2.2, 0.1, 0.75], [1.32, 0.75, 0.61], 1.53),
    ]


def motion(tip, target, grip=0, speed=1):
    """Bound a Cartesian correction without changing its direction."""
    delta = (target - tip) * 26
    delta /= max(1, np.max(np.abs(delta)) / speed)
    return np.r_[delta, grip].astype(np.float32)


def grasp(task, start):
    origin, goal = start["achieved_goal"], start["desired_goal"]
    above = np.array([0, 0, 0.135])
    elevated = goal[2] - origin[2] > 0.045

    def move(k, obs):
        tip, obj = obs["observation"][:3], obs["achieved_goal"]
        if task == REACH:
            t = min(k / 32, 1)
            return motion(
                tip, origin + (goal - origin) * t**3 * (10 - 15 * t + 6 * t * t)
            )
        if k < 8:
            return motion(tip, obj + [0, 0, 0.115], 1)
        if k < 19:
            return motion(tip, obj - [0, 0, 0.006], 1 if k < 15 else -1)
        # Close the loop on object position, accounting for slip in the grasp.
        if k < 26:
            return motion(tip, tip + (origin + above - obj), -1)
        if k < 38 and not elevated:
            return motion(tip, tip + (goal + above - obj), -1)
        if k < 45 or elevated:
            return motion(tip, tip + (goal - obj), -1)
        return motion(tip, tip if k < 48 else tip + [0, 0, 0.09], 1)

    return move


def stroke(start, slide, offset, speed):
    """Approach behind the object, then push the cube or strike the puck."""
    origin, goal = start["achieved_goal"], start["desired_goal"]
    home = start["observation"][:3]
    high = np.array([0, 0, 0.12])
    axis = goal - origin
    axis[2] = 0
    axis /= max(1e-8, np.linalg.norm(axis))
    side = np.array([-axis[1], axis[0], 0]) * offset
    ready = origin - (0.099 if slide else 0.09) * axis
    level = np.array([0, 0, -0.005 if slide else -0.007])
    done = False

    def move(k, obs):
        nonlocal done
        tip, obj = obs["observation"][:3], obs["achieved_goal"]
        if slide:
            if k < 3:
                return motion(tip, home + high * 0.7)
            if k < 10:
                return motion(tip, ready + high)
            if k < 16:
                return motion(tip, ready)
            if k < 20:
                return motion(tip, origin - 0.071 * axis + side + level)
            if k < 25:
                return motion(tip, origin + 0.077 * axis + side + level, speed=speed)
            return motion(tip, tip + [0, 0, 0.03] if k < 30 else tip)
        if k < 5:
            return motion(tip, home + high)
        if k < 14:
            return motion(tip, ready + high)
        if k < 20:
            return motion(tip, ready + side + level)
        dist = np.linalg.norm(obj - goal)
        if done or dist < 0.012:
            done = True
            return motion(tip, tip + [0, 0, 0.03] if tip[2] < 0.54 else tip)
        target = obj - 0.03 * axis + side + level
        return motion(tip, target, speed=min(speed, max(0.19, 10 * dist)))

    return move


def choose_stroke(task, seed, start):
    """Preview a small grid of strokes in a separate environment."""
    slide = task == SLIDE
    offsets = (-18, 18, -12, 12, 6, -6, 0) if slide else (0, 5, -5, 10, -10, 18, -18)
    speeds = (
        (0.75, 0.6, 0.85, 0.7, 0.9, 0.8, 0.65, 1) if slide else (0.47, 0.38, 0.55, 0.29)
    )
    best = np.inf
    with gym.make(task) as preview:
        for mm, speed in product(offsets, speeds):
            obs, _ = preview.reset(seed=seed)
            move = stroke(obs, slide, mm / 1000, speed)
            for k in range(STEPS):
                obs, *_ = preview.step(move(k, obs))
            error = np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"])
            if error < best:
                best, choice = error, (mm / 1000, speed)
            if best < 0.022:
                break
    return stroke(start, slide, *choice)


def fingers(base, start):
    """Follow a smooth fingertip path using a local two-step dynamics model."""
    model = base.model
    scratch = mj.MjData(model)
    spec = mj.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mj.mj_stateSize(model, spec))
    tips = [model.site(f"robot0:S_{f}tip").id for f in ("ff", "mf", "rf", "lf", "th")]
    limits = model.actuator_ctrlrange
    center = limits.mean(axis=1)
    scale = (limits[:, 1] - limits[:, 0]) / 2
    q = base.data.qpos[model.jnt_qposadr[model.actuator_trnid[:, 0]]]
    u = np.clip((q - center) / scale, -1, 1)
    target, origin = start["desired_goal"], start["achieved_goal"]

    def predict(action):
        mj.mj_setState(model, scratch, state, spec)
        scratch.ctrl[:] = center + action * scale
        mj.mj_step(model, scratch, nstep=2 * base.n_substeps)
        return scratch.site_xpos[tips].ravel()

    def move(k, obs):
        mj.mj_getState(model, base.data, state, spec)
        t = min(1, (k + 2) / 28)
        ref = origin + (target - origin) * t**2 * (3 - 2 * t)
        current = predict(u)
        eps = np.where(u > 0.98, -0.005, 0.005)
        jac = np.column_stack(
            [(predict(u + d) - current) / h for d, h in zip(np.diag(eps), eps)]
        )
        step = np.linalg.solve(
            jac.T @ jac + np.eye(len(u)) * 0.004**2, jac.T @ (ref - current)
        )
        gains = np.array([0, 0.3, 0.8, 1])[:, None]
        options = np.clip(u + gains * np.clip(step, -0.25, 0.25), -1, 1)
        u[:] = min(options, key=lambda a: np.linalg.norm(ref - predict(a)))
        return u.astype(np.float32)

    return move


def rollout(env, task, seeds):
    rows, episodes = [], []
    for episode, seed in enumerate(seeds):
        obs, _ = env.reset(seed=seed)
        if task == HAND:
            move = fingers(env.unwrapped, obs)
        elif task in (PUSH, SLIDE):
            move = choose_stroke(task, seed, obs)
        else:
            move = grasp(task, obs)
        for k in range(STEPS):
            action = move(k, obs)
            row = {key: obs[key].copy() for key in GOALS}
            obs, reward, terminated, truncated, info = env.step(action)
            row.update({f"next_{key}": obs[key].copy() for key in GOALS})
            rows.append(
                dict(
                    row,
                    episode=episode,
                    step=k,
                    seed=seed,
                    action=action,
                    reward=reward,
                    terminated=terminated,
                    truncated=truncated,
                    is_success=bool(info["is_success"]),
                )
            )
            if terminated or truncated:
                break
        distance = np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"])
        episodes.append(
            dict(
                seed=seed,
                controls=k + 1,
                distance_m=float(distance),
                reached=bool(info["is_success"]),
            )
        )
    return {name: np.asarray([r[name] for r in rows]) for name in rows[0]}, episodes


def verify(task, out):
    """Replay recorded actions through env.step and check both sides of each step."""
    peak = 0.0
    with (
        gym.make(task) as env,
        h5py.File(out / "state/trajectory.hdf5", "r") as f,
        np.load(out / "transitions.npz", allow_pickle=False) as saved,
    ):
        rows = {key: saved[key] for key in saved.files}
        stream = f["commands"]
        for name, key in (
            ("action", "action"),
            ("segment", "episode"),
            ("control_id", "step"),
        ):
            np.testing.assert_array_equal(stream[name][:], rows[key])
        for i, k in enumerate(rows["step"]):
            if k == 0:
                obs, _ = env.reset(seed=int(rows["seed"][i]))
            for key in GOALS:
                np.testing.assert_array_equal(obs[key], rows[key][i])
            obs, reward, end, limit, info = env.step(rows["action"][i])
            for key in GOALS:
                np.testing.assert_array_equal(obs[key], rows[f"next_{key}"][i])
            for key, value in (
                ("reward", reward),
                ("terminated", end),
                ("truncated", limit),
                ("is_success", bool(info["is_success"])),
            ):
                np.testing.assert_equal(value, rows[key][i])
            np.testing.assert_equal(env.unwrapped.data.time, stream["time"][i])
            error = np.max(np.abs(env.unwrapped.data.qpos - stream["post_q"][i]))
            peak = max(peak, float(error))
    return peak


def run(
    task,
    out,
    *,
    seed=1,
    episodes=2,
    width=320,
    images=True,
    cameras_to_render=None,
    pages=None,
):
    validate(task, seed=seed, width=width, images=images, cameras=cameras_to_render)
    if task not in TASKS:
        raise ValueError(f"Choose an environment from {list(TASKS)}")
    if type(episodes) is not int or episodes < 1:
        raise ValueError("Choose at least one episode")
    out = Path(out)
    state = out / "state"
    with gym.make(task) as env:
        base = env.unwrapped
        views = cameras(task, width)
        names = (
            ["normalized/" + base.model.actuator(i).name for i in range(base.model.nu)]
            if task == HAND
            else ["dx", "dy", "dz", "grip" if task == PICK else "unused"]
        )
        out.mkdir(parents=True, exist_ok=False)
        with record_env(
            env, state, _example=(seed, width), cameras=views, action_names=names
        ) as logged:
            rows, goals = rollout(logged, task, range(seed, seed + episodes))
        np.savez_compressed(out / "transitions.npz", **rows)
        check = replay(state, out / "replay", model=base.model, mode="state")["result"]
        peak = verify(task, out)
        if not check["passed"] or peak > 1e-7:
            raise RuntimeError(
                "The restored state or independent Gymnasium rollout diverged"
            )
        result = dict(
            task=task,
            seed=seed,
            gymnasium=gym.__version__,
            robotics=gymnasium_robotics.__version__,
            mujoco=mj.__version__,
            episodes=goals,
            controls=len(rows["step"]),
            record_hz=round(1 / base.dt),
            cameras=[v["id"] for v in views],
            max_abs_qpos_error=peak,
            reached=all(g["reached"] for g in goals),
        )
        return finish(
            out, result, base.model, images=images, names=cameras_to_render, pages=pages
        )
