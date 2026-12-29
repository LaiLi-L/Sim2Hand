"""Render the five goal-conditioned rollouts with markers from the saved observations."""

import argparse
from itertools import product
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

from film_shapes import BLUE, INK, JADE, ORANGE, SLATE, STEEL, WHITE
from film_shapes import box, circle, disk, line, shape, tint
from film_series import save
import gymnasium as gym
import h5py
import mujoco as mj
import numpy as np

from sim2hand.extract import _encoder, _video
from sim2hand.mj.replay import Source
from sim2hand.mj.trace import jpeg
from sim2hand.mj.view import frame, renderer

ROOT = Path(__file__).resolve().parents[1]
TASK = runpy.run_path(str(ROOT / "examples/mujoco/robotics.py"))
PICK, HAND, SLIDE, PUSH, REACH = TASK["TASKS"]
POSTER = {PICK: 25, HAND: 15, SLIDE: 28, PUSH: 79, REACH: 14}


def light_stage(scene):
    scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
    scene.flags[mj.mjtRndFlag.mjRND_SKYBOX] = 0
    for i in range(scene.nlight):
        light = scene.lights[i]
        light.diffuse[:] = [0.28, 0.30, 0.35] if not i else [0.69, 0.66, 0.62]
        light.ambient[:] = [0.34, 0.36, 0.41] if not i else [0, 0, 0]
        light.specular[:] = [0.25, 0.25, 0.26]
        if i:
            light.castshadow = 1
            light.pos[:] = (1.9, 1.3, 2.75)
            light.dir[:] = (-0.36, -0.20, -0.9113)


def materials(scene, model, hand):
    for i in range(scene.ngeom):
        g = scene.geoms[i]
        if g.objtype != mj.mjtObj.mjOBJ_GEOM:
            g.pos[2] = -25
            continue
        name = model.body(model.geom_bodyid[g.objid]).name
        if name == "robot0:mocap" or model.geom_group[g.objid] == 4:
            g.pos[2] = -25
            continue
        if name == "world":
            g.pos[2] = -25
            continue
        elif name == "table0":
            color = (0.132, 0.176, 0.225)
        elif name == "object0":
            color = ORANGE
        elif hand:
            if "distal" in name:
                color = ORANGE
            elif any(label in name for label in ("knuckle", "wrist", "forearm")):
                color = SLATE
            elif "middle" in name or "thproximal" in name:
                color = BLUE
            else:
                color = WHITE
        elif any(label in name for label in ("flex", "shoulder_lift", "head_tilt")):
            color = BLUE
        elif "finger" in name:
            color = WHITE
        elif any(label in name for label in ("head_pan", "base_link")):
            color = STEEL
        elif "gripper_link" in name:
            color = (0.24, 0.29, 0.38)
        elif "torso_fixed" in name:
            color = SLATE
        else:
            color = WHITE
        tint(g, color)


def target_box(scene, point, half, color):
    for corner in product((-1, 1), repeat=3):
        start = point + np.array(corner) * half
        for axis, sign in enumerate(corner):
            end = start.copy()
            end[axis] -= 0.42 * half * sign
            line(scene, start, end, half * 0.067, color)


def trail(scene, history, size):
    for j, (a, b) in enumerate(zip(history, history[1:])):
        if np.linalg.norm(b - a) > 1e-5:
            alpha = (j + 1) / len(history)
            color = (0.22 + 0.7 * alpha, 0.54 + 0.22 * alpha, 1 - 0.52 * alpha)
            line(scene, a, b, size * (0.5 + 0.5 * alpha), color)


def marks(scene, model, task, goal, history):
    light_stage(scene)
    materials(scene, model, task == HAND)
    box(scene, [1, 0.7, -0.011], [12, 12, 0.01], INK)
    box(scene, [1, 5.1, 1.8], [7, 0.03, 3], INK)
    box(scene, [-2.4, 0.7, 1.8], [0.03, 7, 3], INK)
    if task == HAND:
        for i, tip in enumerate(goal.reshape(5, 3)):
            path = history[:, i * 3 : i * 3 + 3]
            if np.linalg.norm(path[0] - tip) > 0.01:
                shape(scene, mj.mjtGeom.mjGEOM_SPHERE, tip, [0.0028, 0, 0], JADE)
                trail(scene, path[-18:], 0.0009)
        for i in range(-10, 11):
            box(scene, [1 + 0.05 * i, 0.9, 0.0001], [0.00026, 0.5, 0.0001], SLATE)
            box(scene, [1, 0.9 + 0.05 * i, 0.0001], [0.5, 0.00026, 0.0001], SLATE)
        return

    table = model.body("table0")
    half = model.geom_size[table.geomadr[0]]
    x, y, _ = table.pos
    box(scene, [x, y, 0.366], [half[0] + 0.001, half[1] + 0.001, 0.0025], BLUE)
    box(scene, [x, y, 0.36], [half[0] + 0.001, half[1] + 0.001, 0.0035], INK)
    for a in range(-12, 13):
        if abs(a * 0.05) < half[0] - 0.01:
            box(
                scene,
                [x + 0.05 * a, y, 0.40015],
                [0.00042, half[1] - 0.01, 0.00012],
                (0.18, 0.231, 0.298),
            )
        if abs(a * 0.05) < half[1] - 0.01:
            box(
                scene,
                [x, y + 0.05 * a, 0.40015],
                [half[0] - 0.01, 0.00042, 0.00012],
                (0.18, 0.231, 0.298),
            )
    for axis, extent in enumerate(half[:2]):
        for sign in (-1, 1):
            center = np.array([x, y, 0.4003])
            center[axis] += sign * (extent - 0.009)
            span = np.array([half[0] - 0.008, half[1] - 0.008, 0.0003])
            span[axis] = 0.0012
            box(scene, center, span, STEEL)
    for i in range(-int(half[0] * 20), int(half[0] * 20) + 1):
        box(
            scene,
            [x + i * 0.05, y - half[1] + 0.017, 0.4005],
            [0.0011, 0.008 if not i % 2 else 0.004, 0.0003],
            WHITE,
        )
    mark = np.r_[goal[:2], 0.401]
    circle(scene, mark, 0.042, 0.0022, JADE)
    circle(scene, mark, 0.051, 0.0008, JADE)
    if goal[2] > 0.45 or task == REACH:
        target_box(scene, goal, 0.032, JADE)
        for z in np.arange(0.407, goal[2] - 0.033, 0.023):
            disk(scene, [goal[0], goal[1], z], 0.0009, 0.005, JADE)
    if task == REACH:
        shape(scene, mj.mjtGeom.mjGEOM_SPHERE, goal, [0.011, 0, 0], ORANGE)
    trail(scene, history[-28:], 0.003 if task != SLIDE else 0.004)


def film(task, out, width, existing, preview):
    with TemporaryDirectory(dir=out) as temp, gym.make(task) as env:
        work = Path(temp)
        run = existing / task if existing else work / "run"
        if existing:
            result = json.loads((run / "result.json").read_bytes())
        else:
            result = TASK["run"](task, run, images=False, width=width)
        if (
            result["task"] != task
            or not result["reached"]
            or result["max_abs_qpos_error"] > 1e-7
        ):
            raise RuntimeError(f"Check the goal and replay results for {task}")
        src = Source(run / "state", model=env.unwrapped.model)
        with (
            np.load(run / "transitions.npz", allow_pickle=False) as data,
            h5py.File(src.file) as f,
        ):
            samples = f["samples"]
            ids = samples["source"][:]
            np.testing.assert_array_equal(data["action"], f["commands/action"][:])
            np.testing.assert_array_equal(data["episode"][ids], samples["segment"][:])
            positions = data["next_achieved_goal"][ids]
            goals = data["next_desired_goal"][ids]
            starts = np.flatnonzero(data["step"][ids] == 0)
            if len(ids) != result["samples"] or len(starts) != len(result["episodes"]):
                raise ValueError(f"Check the segment lengths for {task}")
            for n, view in enumerate(TASK["cameras"](task, width)):
                stem = task + "-" + view["id"]
                with renderer(src.model, view["resolution"]) as gl:

                    def stream():
                        for k in [POSTER[task]] if preview else range(len(ids)):
                            src.restore(samples, k)
                            start = starts[data["episode"][ids[k]]]
                            pixels, _ = frame(
                                gl,
                                src.model,
                                src.data,
                                view,
                                overlay=lambda scene: marks(
                                    scene,
                                    src.model,
                                    task,
                                    goals[k],
                                    positions[start : k + 1],
                                ),
                            )
                            encoded = jpeg(pixels)
                            if k == POSTER[task] and (preview or not n):
                                (
                                    out / ((stem if preview else task) + ".jpg")
                                ).write_bytes(encoded.tobytes())
                            yield encoded

                    if preview:
                        next(stream())
                    else:
                        path = work / (stem + ".mp4")
                        _video(_encoder(), stream(), result["record_hz"], path)
                        path.replace(out / path.name)
        if not preview:
            values = 1000 * np.linalg.norm(positions - goals, axis=1)
            save(out, task, values, result["record_hz"], starts[1:].tolist())
        result.pop("images")
        return dict(result, width=width)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument(
        "--existing", type=Path, help="Recorded runs named by environment"
    )
    parser.add_argument("--width", type=int, default=960)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    results = {}
    for task in TASK["TASKS"]:
        results[task] = film(task, args.out, args.width, args.existing, args.preview)
        print(task, results[task]["samples"], "samples", flush=True)
    if not args.preview:
        (args.out / "robotics.json").write_bytes(
            (json.dumps(results, indent=2) + "\n").encode()
        )


if __name__ == "__main__":
    main()
