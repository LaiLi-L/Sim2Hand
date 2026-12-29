"""Three Panda manipulation tasks with a fixed controller and wrist camera."""

from contextlib import closing
from importlib.metadata import version
from pathlib import Path

import h5py
import mujoco
import numpy as np
import robosuite as suite
from robosuite.controllers import load_composite_controller_config

from ..adapters.robosuite import record_env
from ..mj import replay
from ..mj.registry import camera_specs
from . import validate
from ._common import finish

TASKS = ("Stack", "TwoArmLift", "PickPlaceCan")


def make(task, seed=12):
    """Keep the caller's NumPy state intact across both placement samplers."""
    saved = np.random.get_state()
    try:
        np.random.seed(seed)
        return _make(task, seed)
    finally:
        np.random.set_state(saved)


def _make(task, seed):
    ctrl = load_composite_controller_config(robot="Panda")
    arms = ctrl["body_parts"]
    arm = arms.get("arms", arms)["right"]
    arm["input_ref_frame"] = "world"
    kw = {}
    if suite.__version__ != "1.5.1":
        kw["seed"] = seed
    double = task.startswith("TwoArm")
    if double:
        kw["env_configuration"] = "parallel"
    env = suite.make(
        task,
        robots=["Panda", "Panda"] if double else "Panda",
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        ignore_done=True,
        lite_physics=False,
        control_freq=20,
        controller_configs=ctrl,
        horizon=1200,
        initialization_noise=None,
        hard_reset=False,
        **kw,
    )
    try:
        # In 1.5.1 the task constructors do not all expose the base seed argument.
        if "seed" not in kw:
            env.rng = np.random.default_rng(seed)
        obs = env.reset()
    except BaseException:
        env.close()
        raise
    return env, obs, arm


def setup(env, task, shift=0.0):
    # Set free joints before the first recording boundary.
    def place(obj, x, y, z):
        env.sim.data.set_joint_qpos(
            obj.joints[0], np.array([x + shift, y, z, 1.0, 0, 0, 0])
        )

    if task == "Stack":
        place(env.cubeA, -0.066, -0.098, 0.822)
        place(env.cubeB, 0.043, 0.105, 0.827)
    elif task == "TwoArmLift":
        place(env.pot, -0.037, 0, 0.863)
    else:
        place(env.objects[env.object_to_id["can"]], 0.051, -0.20, 0.86)
    env.sim.forward()


def drive(task, obs, step, shift=0.0):
    """Feedback in world coordinates. Each step accepts one env.step command."""

    def goto(target, grip, n):
        nonlocal obs
        goals = np.atleast_2d(target)
        for _ in range(n):
            u = []
            for j, pos in enumerate(goals):
                dv = (pos - obs[f"robot{j}_eef_pos"]) * 14
                u.extend([*np.clip(dv, -0.62, 0.62), 0, 0, 0, grip])
            obs = step(np.array(u))

    if task == "Stack":
        for z, u, n in [(1, -1, 18), (0.819, -1, 19), (0.819, 1, 11), (0.988, 1, 20)]:
            goto([-0.066 + shift, -0.098, z], u, n)
        for z, u, n in [
            (0.988, 1, 23),
            (0.875, 1, 18),
            (0.875, -1, 10),
            (1.034, -1, 18),
        ]:
            goto([0.043 + shift, 0.105, z], u, n)
    if task == "TwoArmLift":
        for z, g, n in [
            (1.04, -1, 16),
            (0.912, -1, 17),
            (0.912, 1, 12),
            (1.08, 1, 19),
            (1.153, 1, 15),
            (1.150, 1, 13),
        ]:
            goto([[-0.037 + shift, -0.16, z], [-0.037 + shift, 0.16, z]], g, n)
    if task == "PickPlaceCan":
        for x, y, z, g, n in [
            (0.051, -0.20, 1.01, -1, 21),
            (0.051, -0.20, 0.863, -1, 20),
            (0.051, -0.20, 0.863, 1, 12),
            (0.051, -0.2, 1.045, 1, 20),
            (0.104, 0.11, 1.062, 1, 28),
            (0.19, 0.398, 1.05, 1, 28),
            (0.19, 0.398, 0.922, 1, 15),
            (0.19, 0.398, 0.922, -1, 12),
            (0.19, 0.398, 1.062, -1, 15),
        ]:
            goto([x + shift if y < 0 else x, y, z], g, n)


def camera_and_style(model, task):
    # Presentation settings on the example's own model.
    m = model
    m.vis.global_.offwidth = 1024
    m.vis.global_.offheight = 768
    m.vis.quality.shadowsize = 4096
    m.vis.map.shadowclip = 1.25 / m.stat.extent
    m.vis.map.shadowscale = 1.08
    m.light_cutoff[:] = 31
    m.vis.quality.offsamples = 8
    m.light_castshadow[:] = 1
    m.light_pos[0] = [0.25, -0.39, 2.5]
    m.light_dir[0] = [-0.30, 0.4, -0.87]
    m.light_diffuse[:] = 0.45
    m.light_specular[:] = 0.16
    m.vis.headlight.ambient[:] = 0.43
    m.vis.headlight.diffuse[:] = 0.225
    m.vis.headlight.specular[:] = 0.07

    def finish(j, color):
        m.geom_matid[j] = -1
        m.geom_rgba[j, :3] = color

    for j in range(m.ngeom):
        if m.geom_group[j] != 1:
            continue
        name = m.geom(j).name
        owner = m.body(m.geom_bodyid[j]).name
        if name.startswith("wall") or name == "floor":
            finish(j, [0.20, 0.24, 0.31])
        if name == "table_visual":
            finish(j, [0.49, 0.55, 0.61] if task == "Stack" else [0.26, 0.32, 0.38])
        if owner == "cubeA_main":
            finish(j, [1.0, 0.31, 0.08])
        if owner == "cubeB_main":
            finish(j, [0.02, 0.55, 0.51])
        if owner == "pot_root":
            finish(
                j,
                [0.11, 0.68, 0.63]
                if not name.startswith("pot_handle")
                else [0.12, 0.22, 0.25],
            )
        if owner == "bin1":
            finish(j, [0.49, 0.55, 0.67])
        if owner == "bin2":
            finish(j, [0.22, 0.30, 0.4])
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.azimuth, cam.elevation, cam.distance, cam.lookat[:] = {
        "Stack": (143, -27, 0.678, [-0.027, 0, 0.93]),
        "TwoArmLift": (161, -21, 1.47, [-0.14, 0, 1.081]),
        "PickPlaceCan": (165, -33, 1.23, [0.055, 0.02, 0.98]),
    }[task]
    opt = mujoco.MjvOption()
    opt.geomgroup[0] = 0
    opt.sitegroup[:] = 0
    return cam, opt


def cameras(m, task, width):
    """A fixed world camera and a pinhole attached to the first hand."""
    cam, _ = camera_and_style(m, task)
    m.vis.quality.offsamples = 4
    if width <= 480:
        m.vis.quality.shadowsize = 2048
    m.geom_matid[m.geom_group == 0] = -1
    m.geom_rgba[m.geom_group == 0, 3] = 0
    m.site_rgba[:, 3] = 0
    az, el = np.deg2rad((cam.azimuth, cam.elevation))
    direction = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    center = np.array(cam.lookat)
    h = width * 3 // 4
    overview = dict(
        id="overview",
        parent="world",
        offset=(center - cam.distance * direction).tolist(),
        look_at=center.tolist(),
        up=[0, 0, 1],
        fx_px=float(h / (2 * np.tan(np.deg2rad(m.vis.global_.fovy / 2)))),
        resolution=[width, h],
        projection="pinhole",
        consumers=["training"],
        mode="deferred",
    )
    hand = next(v for v in camera_specs(m, width) if v["id"] == "robot0_eye_in_hand")
    offset, focus, scale = {
        "Stack": ([0.115, -0.048, 0.068], 0.12, 0.73),
        "TwoArmLift": ([0.13, 0.11, 0.046], 0.12, 0.71),
        "PickPlaceCan": ([0.156, 0.036, 0.058], 0.119, 0.79),
    }[task]
    hand.update(
        id="wrist",
        offset=offset,
        look_at=[0, 0, focus],
        up=[0, 0, -1],
        fx_px=width * scale,
    )
    return [overview, hand]


def start(env, task, shift):
    # Discard the contact solver estimate from robosuite's random object placement.
    env.sim.data._data.qacc_warmstart[:] = 0
    setup(env, task, shift)
    # A relative-pose sensor can precede its source in the sensor list.
    # Populate both at t=0 without advancing their sampling clocks.
    for _ in range(2):
        for sensor in env._observables.values():
            sensor.update(timestep=0.0, obs_cache=env._obs_cache, force=True)
    return env._get_observations()


def collect(env, trial, task, shift, obs):
    rows = dict(action=[], reward=[], done=[], success=[])
    for key, value in obs.items():
        rows["obs_" + key] = [np.array(value, copy=True)]

    def step(action):
        rows["action"].append(action.copy())
        current, reward, done, _ = trial.step(action)
        rows["reward"].append(reward)
        rows["done"].append(done)
        rows["success"].append(bool(env._check_success()))
        for key, value in current.items():
            rows["obs_" + key].append(np.array(value, copy=True))
        return current

    drive(task, obs, step, shift)
    return {key: np.stack(values) for key, values in rows.items()}


def verify(task, seed, shift, out):
    """Check saved commands in a fresh controller on this host."""

    def delta(a, b):
        if (
            np.shape(a) != np.shape(b)
            or not np.isfinite(a).all()
            or not np.isfinite(b).all()
        ):
            raise RuntimeError(
                "Invalid observation or position during controller replay"
            )
        return float(np.max(np.abs(a - b)))

    with (
        closing(make(task, seed)[0]) as env,
        h5py.File(out / "state/trajectory.hdf5") as f,
        np.load(out / "transitions.npz", allow_pickle=False) as archive,
    ):
        rows = dict(archive)
        commands = f["commands"]
        np.testing.assert_equal(commands["action"][:], rows["action"])
        obs = start(env, task, shift)
        q_error = obs_error = 0.0
        for i in range(len(rows["action"]) + 1):
            if i:
                k = i - 1
                obs, reward, done, _ = env.step(rows["action"][k])
                np.testing.assert_equal(reward, rows["reward"][k])
                np.testing.assert_equal(done, rows["done"][k])
                np.testing.assert_equal(env._check_success(), rows["success"][k])
                q_error = max(q_error, delta(env.sim.data.qpos, commands["post_q"][k]))
                np.testing.assert_equal(env.sim.data.time, commands["time"][k])
            for key, value in obs.items():
                obs_error = max(obs_error, delta(value, rows["obs_" + key][i]))
        if q_error > 1e-7 or obs_error > 1e-6:
            raise RuntimeError(
                f"Command replay drift: qpos {q_error:g}, observation {obs_error:g}"
            )
        return dict(max_abs_qpos_error=q_error, max_abs_observation_error=obs_error)


def placement(seed):
    """Keep the gallery layout at seed 1 and otherwise vary the reach by up to 1 cm."""
    return 0.0 if seed == 1 else float(np.random.default_rng(seed).uniform(-0.01, 0.01))


def run(
    task, out, *, seed=1, width=320, images=True, cameras_to_render=None, pages=None
):
    validate(task, seed=seed, width=width, images=images, cameras=cameras_to_render)
    if task not in TASKS:
        raise ValueError(f"Choose an environment from {TASKS}")
    out = Path(out)
    state = out / "state"
    shift = placement(seed)
    with closing(make(task, seed)[0]) as env:
        model = env.sim.model._model
        obs = start(env, task, shift)
        specs = cameras(model, task, width)
        labels = [
            f"robot{i}_{name}"
            for i in range(len(env.robots))
            for name in ("dx", "dy", "dz", "drot_x", "drot_y", "drot_z", "gripper")
        ]
        out.mkdir(parents=True, exist_ok=False)
        with record_env(
            env,
            state,
            cameras=specs,
            action_names=labels,
            task=task,
            _example=(seed, width),
        ) as trial:
            rows = collect(env, trial, task, shift, obs)
        np.savez_compressed(out / "transitions.npz", **rows)
        controller = verify(task, seed, shift, out)
        check = replay(state, out / "replay", model=model, mode="state")["result"]
        if not check["passed"]:
            raise RuntimeError("MuJoCo state replay diverged")
        steps = len(rows["action"])
        hits = np.flatnonzero(rows["success"])
        reached = bool(rows["success"][-10:].all())
        result = dict(
            task=task,
            seed=seed,
            robosuite=version("robosuite"),
            controller_replay=controller,
            mujoco=mujoco.__version__,
            record_hz=int(env.control_freq),
            controls=steps,
            physics_steps=round(env.sim.data.time / model.opt.timestep),
            cameras=[v["id"] for v in specs],
            max_abs_qpos_error=check["max_abs_qpos_error"],
            episodes=[dict(seed=seed, controls=steps, reached=reached, shift_m=shift)],
            episode_return=float(rows["reward"].sum()),
            success_frames=len(hits),
            first_success=int(hits[0]) if len(hits) else None,
            reached=reached,
        )
        return finish(
            out, result, model, images=images, names=cameras_to_render, pages=pages
        )
