"""Render the Control Suite recordings with world-space rulers and motion trails.

Record with examples/mujoco/control.py --task NAME --no-images --out RUNS/NAME.
Pass --runs RUNS. The optional --preview writes a still from both camera angles.
"""

import argparse
from contextlib import closing
import json
from math import cos, pi, sin
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import h5py
import mujoco as mj
import numpy as np

from film_series import save
from film_shapes import (
    BLUE,
    INK,
    JADE,
    ORANGE,
    SLATE,
    STEEL,
    WHITE,
    box,
    circle,
    disk,
    line,
    shape,
    tint,
)
from sim2hand.extract import _encoder, _video
from sim2hand.mj.replay import Source
from sim2hand.mj.trace import _target, draw_trail, frames, jpeg
from sim2hand.mj.view import frame, renderer

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = runpy.run_path(str(ROOT / "examples/mujoco/control.py"))
CUP, SPIN, RUN, SWIM = EXAMPLE["TASKS"]
# Trail length and poster sample.
STILLS = {CUP: (32, 39), SPIN: (12, 58), RUN: (24, 117), SWIM: (56, 72)}
AQUA = (0.10, 0.63, 0.81)
GOLD = (1.0, 0.68, 0.14)
NIGHT = (0.083, 0.12, 0.18)


def sphere(scene, center, radius, color):
    return shape(scene, mj.mjtGeom.mjGEOM_SPHERE, center, [radius, 0, 0], color)


def hub(scene, p, radius):
    for i, (width, color) in enumerate(
        ((1, INK), (0.74, STEEL), (0.48, WHITE), (0.22, INK))
    ):
        center = p - [0, radius * (1.09 + 0.11 * i), 0]
        cap = shape(
            scene,
            mj.mjtGeom.mjGEOM_CYLINDER,
            center,
            [width * radius, radius * 0.09, 0],
            color,
        )
        cap.mat[:] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]


def backdrop(scene):
    box(scene, [0, 0, -0.013], [2, 2, 0.0129], INK)
    box(scene, [0, 0.4, 0.5], [2, 0.015, 1.1], NIGHT)
    for i in range(-14, 15):
        box(scene, [i * 0.1, 0.383, 0.5], [0.00046, 0.001, 0.65], SLATE)
    for i in range(12):
        box(scene, [0, 0.383, i * 0.1], [1.5, 0.001, 0.00046], SLATE)
    for i in range(-20, 21):
        box(
            scene,
            [i * 0.025, 0.04, 0.013],
            [0.001, 0.002, 0.012 if i % 4 == 0 else 0.006],
            STEEL,
        )


def cup(scene, d):
    backdrop(scene)
    center = d.body("cup").xpos
    ball = d.body("ball").xpos
    for sign in (-1, 1):
        corner = center + [0.05 * sign, 0, 0]
        line(scene, corner, corner - [0, 0, 0.014], 0.009, JADE)
        sphere(scene, corner, 0.0092, JADE)
    line(scene, center - [0.024, 0, 0.10], center + [0.024, 0, -0.10], 0.009, BLUE)
    # A small equator makes the ball legible against the string.
    circle(scene, ball, 0.0245, 0.00145, GOLD)
    for sign in (-1, 1):
        x = sign * 0.36
        for i in range(1, 33):
            box(
                scene,
                [x, 0.1, i * 0.025],
                [0.012 if not i % 4 else 0.005, 0.002, 0.0009],
                STEEL,
            )


def finger(scene, d):
    backdrop(scene)
    for name in ("proximal", "distal", "spinner"):
        hub(scene, d.body(name).xpos, 0.036 if name == "spinner" else 0.031)
    p = d.body("spinner").xpos
    for i in range(48):
        a = pi * i / 24
        v = np.array([cos(a), 0, sin(a)])
        base = p + [0, 0.084, 0]
        line(
            scene,
            base + 0.169 * v,
            base + (0.186 if i % 6 == 0 else 0.177) * v,
            0.0016,
            WHITE if i % 6 == 0 else STEEL,
        )
    # The tracked point is the tip site on the blade, not the stationary axle.
    tip = d.site("tip").xpos
    sphere(scene, tip, 0.017, JADE).emission = 0.25
    sphere(scene, 2 * p - tip, 0.013, INK)


def track(scene, d):
    # Marks are spaced by 0.25 m in the world, independent of camera motion.
    center = round(d.body("torso").xpos[0])
    box(scene, [5, 1.04, 1.4], [14, 0.015, 1.45], NIGHT)
    box(scene, [5, 0, -0.05], [14, 6, 0.0499], INK)
    box(scene, [18, 0, 1.4], [0.02, 6, 1.45], NIGHT)
    for i in range(-20, 21):
        x = center + 0.25 * i
        box(scene, [x, 0, 0.0009], [0.003, 1, 0.0008], SLATE)
        box(
            scene,
            [x, -0.54, 0.002],
            [0.011 if not i % 4 else 0.006, 0.08 if not i % 4 else 0.038, 0.001],
            WHITE if not i % 4 else STEEL,
        )
        if not i % 4:
            box(scene, [x, 1.02, 0.5], [0.004, 0.002, 0.52], SLATE)
            box(scene, [x, 1.015, 0.31], [0.022, 0.004, 0.055], ORANGE)
        if not i % 2:
            box(scene, [x, 0.54, 0.002], [0.09, 0.012, 0.001], GOLD)
    for y in (-0.67, 0.67):
        box(scene, [center, y, 0.003], [5, 0.012, 0.002], STEEL)
    for body in ("fthigh", "fshin", "ffoot", "bthigh", "bshin", "bfoot"):
        hub(scene, d.body(body).xpos, 0.051 if "thigh" in body else 0.038)
    head = d.geom("head").xpos
    sphere(scene, head - [0, 0.042, 0], 0.026, INK)
    sphere(scene, head - [0, 0.066, 0], 0.014, JADE).emission = 0.4


def reef(scene, d):
    # Sparse rings at fixed depths give an oblique camera a stable reference.
    floor = (0.056, 0.22, 0.275)
    box(scene, [0, 0.62, 0.56], [2, 0.02, 0.68], (0.045, 0.22, 0.29))
    box(scene, [1.45, 0, 0.56], [0.02, 1, 0.68], (0.045, 0.22, 0.29))
    box(scene, [0, 0, 0.001], [1.5, 1.5, 0.001], floor)
    for i in range(-8, 9):
        box(scene, [i * 0.1, 0, 0.002], [0.00035, 1, 0.0001], (0.083, 0.31, 0.37))
        box(scene, [0, i * 0.1, 0.002], [1, 0.00035, 0.0001], (0.083, 0.31, 0.37))
    for x, y, r in (
        (-0.16, 0.22, 0.076),
        (0.27, -0.21, 0.092),
        (-0.18, -0.20, 0.065),
        (0.28, 0.12, 0.05),
        (-0.13, -0.045, 0.028),
    ):
        for ring in (r, r * 0.65):
            circle(scene, np.array([x, y, 0.002]), ring, 0.0006, (0.085, 0.33, 0.39))
    target = d.geom("target").xpos
    disk(scene, [*target[:2], 0.002], 0.027, 0.0005, (0.147, 0.43, 0.46))
    circle(scene, target, 0.049, 0.00135, GOLD)
    sphere(scene, target, 0.011, GOLD).emission = 0.38
    p = d.body("torso").xpos
    r = d.body("torso").xmat.reshape(3, 3)
    for side in (-1, 1):
        eye = p + r @ [side * 0.008, 0.053, 0.012]
        sphere(scene, eye, 0.007, INK)
        sphere(scene, eye + r @ [side * 0.005, 0.002, 0.002], 0.0026, WHITE)
    for y in (-0.045, -0.06):
        line(scene, p + r @ [0, y, -0.016], p + r @ [0, y, 0.016], 0.009, BLUE)


def decorate(task, scene, model, data):
    scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
    scene.flags[mj.mjtRndFlag.mjRND_SKYBOX] = 0
    for i in range(scene.nlight):
        light = scene.lights[i]
        light.diffuse[:] = [0.67, 0.69, 0.76] if not i else [0.25, 0.25, 0.27]
        light.ambient[:] = [0.35, 0.36, 0.4] if not i else [0, 0, 0]
        light.specular[:] = [0.26, 0.27, 0.3]
    colors = {
        "ground": INK,
        "ball": ORANGE,
        "proximal": WHITE,
        "distal": BLUE,
        "fingertip": ORANGE,
        "cap1": WHITE,
        "cap2": STEEL,
        "head": GOLD,
        "torso": ORANGE if task == RUN else WHITE,
        "bthigh": GOLD,
        "fthigh": GOLD,
        "bshin": STEEL,
        "fshin": STEEL,
        "bfoot": WHITE,
        "ffoot": WHITE,
        "tail1": BLUE,
        "tail2": AQUA,
        "mouth": ORANGE,
        "lower_mouth": GOLD,
        "back_fin": AQUA,
        "eye": INK,
    }
    for i in range(scene.ngeom):
        g = scene.geoms[i]
        if g.objtype == mj.mjtObj.mjOBJ_TENDON:
            tint(g, STEEL)
        if g.objtype != mj.mjtObj.mjOBJ_GEOM:
            continue
        name = model.geom(g.objid).name
        if name == "target" and task == SWIM:
            tint(g, ORANGE)
            g.rgba[3] = 0.42
        else:
            tint(
                g,
                colors.get(
                    name, WHITE if task == CUP else (AQUA if task == SWIM else SLATE)
                ),
            )
    {CUP: cup, SPIN: finger, RUN: track, SWIM: reef}[task](scene, data)


def chart(out, task, run, hz):
    with (
        h5py.File(run / "state/trajectory.hdf5") as f,
        np.load(run / "transitions.npz", allow_pickle=False) as rows,
    ):
        q = f["samples/q"][:]
        if task == CUP:
            values = 1000 * (q[:, 3] + 0.2)
        elif task == SPIN:
            values = f["samples/velocity"][:, 2]
        elif task == RUN:
            values = q[:, 0] - f["initial/q"][0, 0]
        else:
            values = 1000 * np.linalg.norm(
                rows["obs_target"][f["samples/source"][:] + 1], axis=1
            )
    save(out, task, values, hz)


def still(src, target, view, tail, sample, overlay):
    attr, k = target
    trail = []
    with h5py.File(src.file) as f, renderer(src.model, view["resolution"]) as gl:
        for i in range(max(sample - tail + 1, 0), sample + 1):
            src.restore(f["samples"], i)
            trail.append(getattr(src.data, attr)[k].copy())

        def draw(scene):
            overlay(scene, src.model, src.data)
            draw_trail(scene, trail, src.model.stat.extent * 0.0038)

        return jpeg(frame(gl, src.model, src.data, view, overlay=draw)[0])


def film(task, run, out, width, preview):
    result = json.loads((run / "result.json").read_bytes())
    if result["task"] != task or result["max_abs_qpos_error"] > 1e-7:
        raise ValueError(f"Check the replay for {task}")
    tail, sample = STILLS[task]
    with (
        closing(EXAMPLE["load"](task, result["seed"])) as env,
        TemporaryDirectory(dir=out) as tmp,
    ):
        env.reset()
        src = Source(run / "state", model=env.physics.model.ptr)
        kind, name = EXAMPLE["TASKS"][task][2]
        target = _target(
            src.model,
            name if kind == "body" else None,
            name if kind == "site" else None,
        )

        def overlay(scene, model, data):
            decorate(task, scene, model, data)

        for index, view in enumerate(EXAMPLE["cameras"](task, width)):
            stem = task + "-" + view["id"]
            if preview:
                pixels = still(src, target, view, tail, sample, overlay)
                (out / (stem + ".jpg")).write_bytes(pixels.tobytes())
                continue

            def stream():
                for k, pixels in frames(
                    src,
                    target,
                    view,
                    tail=tail,
                    overlay=overlay,
                    radius=src.model.stat.extent * 0.0038,
                ):
                    data = jpeg(pixels)
                    if k == sample and index == 0:
                        (out / (task + ".jpg")).write_bytes(data.tobytes())
                    yield data

            dest = Path(tmp) / (stem + ".mp4")
            _video(_encoder(), stream(), result["record_hz"], dest)
            dest.replace(out / dest.name)
        if not preview:
            chart(out, task, run, result["record_hz"])
    result.pop("images")
    return dict(result, trace=name, tail=tail, width=width)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "docs/media/tasks")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--width", type=int, default=960)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    results = {}
    for task in STILLS:
        results[task] = film(task, args.runs / task, args.out, args.width, args.preview)
        print(task, results[task]["samples"], "samples", flush=True)
    if not args.preview:
        (args.out / "control.json").write_bytes(
            (json.dumps(results, indent=2) + "\n").encode()
        )


if __name__ == "__main__":
    main()
