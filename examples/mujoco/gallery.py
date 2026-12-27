"""Reproduce the three MuJoCo clips from new Sim2Hand state recordings.

Requires robosuite 1.5.1, MuJoCo 3.2.3, Pillow and FFmpeg. Run in a fresh
output folder. This is a scripted demo, separate from the Isaac trials.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import h5py
import numpy as np
import mujoco
import robosuite as suite
from robosuite.controllers import load_composite_controller_config
from PIL import Image

import sim2hand as s2h
from sim2hand.adapters.robosuite import DualPanda
from sim2hand.session import Stamp
from sim2hand.contracts import swap_osc

TASKS = ("Stack", "TwoArmLift", "PickPlaceCan")


def make(task):
    ctrl = load_composite_controller_config(robot="Panda")
    arms = ctrl["body_parts"]
    arm = arms.get("arms", arms)["right"]
    arm["input_ref_frame"] = "world"
    np.random.seed(12)
    kw = {}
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
    env.rng = np.random.default_rng(12)
    obs = env.reset()
    return env, obs, arm


class SinglePanda:
    """Host owns the OSC step. Save every free pose, plus native state for the video."""

    def __init__(self, env, task, controller):
        self.task, self.ctrl, self.sim = task, controller, env.sim
        self.names = [f"robot0_joint{i}" for i in range(1, 8)] + [
            f"gripper0_right_finger_joint{i}" for i in (1, 2)
        ]
        m = self.sim.model
        self.idx = [m.get_joint_qpos_addr(k) for k in self.names]
        self.free = {
            m.body_id2name(int(m.jnt_bodyid[j])): int(m.jnt_qposadr[j])
            for j in range(m.njnt)
            if m.jnt_type[j] == 0
        }
        self.dt = float(m.opt.timestep)
        if abs(25 * self.dt - 1 / 20) > 1e-9 or env.action_dim != 7:
            raise ValueError("Expected 20 Hz single arm OSC with 25 substeps")

    def describe(self):
        return dict(
            backend="robosuite",
            profile="panda_gallery_osc",
            task=self.task,
            seed=12,
            joints=self.names,
            units=["rad"] * 7 + ["m", "m"],
            action_names=[
                "dx",
                "dy",
                "dz",
                "drot_x",
                "drot_y",
                "drot_z",
                "gripper_command",
            ],
            controller="normalized OSC_POSE",
            controller_config=self.ctrl,
            objects=list(self.free),
            clock=dict(hz=20, source="control"),
            physics_dt=self.dt,
            cameras=[],
            frame="world xyz (m) + wxyz",
        )

    def stamp(self):
        t = float(self.sim.data.time)
        return Stamp(round(20 * t), t, round(t / self.dt))

    def q(self):
        return self.sim.data.qpos[self.idx]

    def snapshot(self):
        q = self.sim.data.qpos
        return dict(
            q=self.q(),
            objects=np.stack([q[k : k + 7] for k in self.free.values()]),
            native_qpos=q.copy(),
            velocity=self.sim.data.qvel.copy(),
        )


class LiftAdapter(DualPanda):
    def describe(self):
        return dict(super().describe(), task="TwoArmLift")


def setup(env, task):
    # Fixed initial placement, before the first recording boundary.
    def place(obj, x, y, z):
        env.sim.data.set_joint_qpos(obj.joints[0], np.array([x, y, z, 1.0, 0, 0, 0]))

    if task == "Stack":
        place(env.cubeA, -0.066, -0.098, 0.822)
        place(env.cubeB, 0.043, 0.105, 0.827)
    elif task == "TwoArmLift":
        place(env.pot, -0.037, 0, 0.863)
    else:
        place(env.objects[env.object_to_id["can"]], 0.051, -0.20, 0.86)
    env.sim.forward()


def collect(e, obs, task, host, rec):
    success = []
    positions = []

    def goto(target, grip, n):
        nonlocal obs
        goals = np.atleast_2d(target)
        for _ in range(n):
            u = []
            for j, pos in enumerate(goals):
                dv = (pos - obs[f"robot{j}_eef_pos"]) * 14
                u.extend([*np.clip(dv, -0.62, 0.62), 0, 0, 0, grip])
            k = len(positions)
            action = np.array(u)
            # DualPanda uses left-first action order. robosuite expects robot0 first.
            pair = task == "TwoArmLift"
            cmd = swap_osc(action) if pair else action
            rec.before_step(host.q(), cmd, control_id=k)
            obs, _, _, _ = e.step(host.command(cmd) if pair else cmd)
            rec.after_step(control_id=k)
            positions.append(e.sim.data.qpos.copy())
            success.append(bool(e._check_success()))

    if task == "Stack":
        for z, u, n in [(1, -1, 18), (0.819, -1, 19), (0.819, 1, 11), (0.988, 1, 20)]:
            goto([-0.066, -0.098, z], u, n)
        for z, u, n in [
            (0.988, 1, 23),
            (0.875, 1, 18),
            (0.875, -1, 10),
            (1.034, -1, 18),
        ]:
            goto([0.043, 0.105, z], u, n)
    if task == "TwoArmLift":
        for z, g, n in [
            (1.04, -1, 16),
            (0.912, -1, 17),
            (0.912, 1, 12),
            (1.08, 1, 19),
            (1.153, 1, 15),
            (1.150, 1, 13),
        ]:
            goto([[-0.037, -0.16, z], [-0.037, 0.16, z]], g, n)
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
            goto([x, y, z], g, n)

    if not all(success[-10:]):
        raise RuntimeError("Task did not satisfy its final success check")
    return np.stack(positions), success


def camera_and_style(model, task):
    # Only the separate visualization pass uses this light rig and palette.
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


def frames(
    env,
    task,
    seq,
    output,
):
    m = env.sim.model._model
    d = env.sim.data._data
    cam, opt = camera_and_style(m, task)
    with mujoco.Renderer(m, height=576, width=768) as r:
        for k in range(len(seq)):
            d.qpos[:] = seq[k]
            mujoco.mj_forward(m, d)
            r.update_scene(d, camera=cam, scene_option=opt)
            r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
            r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
            Image.fromarray(r.render()).save(
                output / f"{task}-{k:03d}.jpg", quality=95, subsampling=0
            )


def record(out, task, ffmpeg):
    env, obs, arm = make(task)
    try:
        setup(env, task)
        host = (
            LiftAdapter(env, seed=12, controller=arm)
            if task == "TwoArmLift"
            else SinglePanda(env, task, arm)
        )
        folder = out / task
        with s2h.attach(
            host, output=folder, config=s2h.Config(preset="minimal", record_hz=20)
        ) as session:
            original, success = collect(env, obs, task, host, session)
        with h5py.File(folder / "trajectory.hdf5") as f:
            seq = f["samples/native_qpos"][:]
            if not np.array_equal(original, seq) or not np.array_equal(
                f["samples/control_id"][:], np.arange(len(original))
            ):
                raise RuntimeError("Host and saved samples differ")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "sim2hand",
                "validate",
                str(folder),
                "--json",
                str(folder / "check.json"),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        checked = json.loads((folder / "check.json").read_text(encoding="utf-8"))
        if (
            checked["missed"]
            or checked["missing_ticks"]
            or checked["frames"] != len(seq)
        ):
            raise ValueError("Unexpected sample schedule")
        stats = dict(
            task=task,
            controls=len(seq),
            physics_steps=len(seq) * 25,
            hz=20,
            seconds=len(seq) / 20,
            final_success=success[-1],
            success_frames=sum(success),
            first_success=success.index(True),
            native_qpos_exact=True,
        )
        print(stats, flush=True)
        video = out / (task + ".mp4")
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            frames(env, task, seq, Path(tmp))
            subprocess.run(
                [
                    ffmpeg,
                    "-nostdin",
                    "-v",
                    "error",
                    "-framerate",
                    "20",
                    "-i",
                    str(Path(tmp) / (task + "-%03d.jpg")),
                    "-vf",
                    "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "4",
                    "-crf",
                    "16",
                    "-preset",
                    "medium",
                    "-movflags",
                    "+faststart",
                    "-an",
                    str(video),
                ],
                check=True,
            )
        return stats
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    results = [record(args.out, t, args.ffmpeg) for t in TASKS]
    (args.out / "tasks.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
