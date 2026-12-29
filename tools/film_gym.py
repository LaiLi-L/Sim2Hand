"""Render the Gymnasium examples with world-space reference marks and motion trails."""

import argparse
import json
from math import cos, pi, sin
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import gymnasium as gym
import mujoco as mj
import numpy as np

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
from sim2hand.mj.trace import _target, frames, jpeg

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = runpy.run_path(str(ROOT / "examples/mujoco/gym_tasks.py"))
# Body, site, length of the path in samples, poster sample.
TRACES = {
    "Reacher-v5": ("fingertip", None, 50, 24),
    "Swimmer-v5": ("torso", None, 52, 70),
    "InvertedDoublePendulum-v5": (None, "tip", 36, 36),
}


def stage(scene, model, data):
    """Reference rulers, pivot caps and high-contrast materials for the films."""
    swimmer = model.nu == 2 and model.nq == 5
    reach = model.nu == 2 and model.nq == 4
    scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
    scene.flags[mj.mjtRndFlag.mjRND_SKYBOX] = 0
    for i in range(scene.nlight):
        light = scene.lights[i]
        light.diffuse[:] = [0.72, 0.74, 0.78] if not i else [0.25, 0.25, 0.27]
        light.ambient[:] = [0.32, 0.33, 0.36] if not i else [0, 0, 0]
        light.specular[:] = [0.23, 0.24, 0.25]
    for i in range(scene.ngeom):
        g = scene.geoms[i]
        if g.objtype != mj.mjtObj.mjOBJ_GEOM:
            continue
        name = model.geom(g.objid).name
        if reach:
            color = dict(
                ground=INK,
                root=STEEL,
                link0=WHITE,
                link1=BLUE,
                fingertip=JADE,
                target=ORANGE,
            ).get(name, SLATE)
        elif swimmer:
            color = [(0.045, 0.135, 0.195), ORANGE, WHITE, BLUE][g.objid]
        else:
            color = dict(rail=STEEL, cart=ORANGE, cpole=BLUE, cpole2=WHITE).get(
                name, INK
            )
        tint(g, color)
    if reach:
        disk(scene, [0, 0, -0.002], 0.248, 0.003, SLATE)
        disk(scene, [0, 0, 0], 0.222, 0.0015, (0.081, 0.111, 0.151))
        for i in range(60):
            angle = i * pi / 30
            u = np.array([cos(angle), sin(angle), 0.0])
            z = [0.0, 0.0, 0.0016]
            line(
                scene,
                z + u * 0.228,
                z + u * (0.242 if not i % 5 else 0.235),
                0.0009,
                WHITE if not i % 5 else STEEL,
            )
        p = data.body("target").xpos.copy()
        p[2] = 0.003
        circle(scene, p, 0.018, 0.0017, ORANGE)
        circle(scene, p, 0.023, 0.00062, ORANGE)
        for name in ("body0", "body1"):
            x, y, _ = data.body(name).xpos
            disk(scene, [x, y, 0.016], 0.015, 0.009, STEEL)
            disk(scene, [x, y, 0.024], 0.0105, 0.003, WHITE)
            disk(scene, [x, y, 0.026], 0.0058, 0.002, INK)
    elif swimmer:
        # The center line is one metre between major marks.
        for i in range(-12, 16):
            x = i * 0.25
            box(scene, [x, 0, -0.0995], [0.002, 5, 0.0005], (0.095, 0.23, 0.29))
            for sign in (-1, 1):
                box(
                    scene,
                    [x, sign * 1.15, -0.098],
                    [0.008, 0.08 if i % 4 == 0 else 0.03, 0.001],
                    STEEL,
                )
        for i in range(-12, 13):
            box(
                scene, [0.5, i * 0.25, -0.0995], [4, 0.002, 0.0005], (0.095, 0.23, 0.29)
            )
        for sign in (-1, 1):
            box(scene, [0, sign * 1.26, -0.097], [6, 0.009, 0.003], (0.10, 0.42, 0.50))
        for name in ("mid", "back"):
            x, y, _ = data.body(name).xpos
            disk(scene, [x, y, 0], 0.115, 0.10, INK)
            disk(scene, [x, y, 0.102], 0.08, 0.009, STEEL)
            disk(scene, [x, y, 0.113], 0.056, 0.005, WHITE)
    else:
        box(scene, [0, 0.72, 0.6], [3, 0.01, 2], (0.085, 0.112, 0.155))
        box(scene, [0, 0, -0.215], [6, 6, 0.035], INK)
        box(scene, [0, 0, -0.13], [1.2, 0.11, 0.044], SLATE)
        for i in range(-10, 11):
            box(
                scene,
                [0.1 * i, -0.116, -0.127],
                [0.003, 0.003, 0.025 if not i % 5 else 0.012],
                WHITE,
            )
        for i in range(-7, 8):
            box(scene, [i * 0.2, 0.7, 0.6], [0.001, 0.003, 0.83], SLATE)
        for i in range(8):
            box(scene, [0, 0.697, i * 0.2], [2, 0.002, 0.001], SLATE)
        for name in ("pole", "pole2"):
            x, _, z = data.body(name).xpos
            line(scene, [x, -0.07, z], [x, 0.07, z], 0.059, INK)
            line(scene, [x, -0.097, z], [x, -0.065, z], 0.039, STEEL)
            line(scene, [x, -0.12, z], [x, -0.105, z], 0.027, WHITE)
        shape(
            scene, mj.mjtGeom.mjGEOM_SPHERE, data.site("tip").xpos, [0.055, 0, 0], JADE
        )


def film(task, out, width, *, preview=False, existing=None):
    body, site, length, sample = TRACES[task]
    with TemporaryDirectory(dir=out) as temp, gym.make(task) as env:
        work = Path(temp)
        run = Path(existing) / task if existing else work / "run"
        if existing:
            result = json.loads((run / "result.json").read_bytes())
        else:
            result = EXAMPLE["run"](task, run, images=False, width=width)
        if not result["reached"] or result["max_abs_qpos_error"] > 1e-7:
            raise RuntimeError(f"{task} goal or replay failed")
        src = Source(run / "state", model=env.unwrapped.model)
        target = _target(src.model, body, site)
        for index, view in enumerate(EXAMPLE["cameras"](task, src.model, width)):
            name = task + "-" + view["id"]

            def stream():
                for k, pixels in frames(src, target, view, tail=length, overlay=stage):
                    if preview and k < sample:
                        continue
                    data = jpeg(pixels)
                    if k == sample and (preview or not index):
                        (out / ((name if preview else task) + ".jpg")).write_bytes(
                            data.tobytes()
                        )
                    yield data

            if preview:
                next(stream())
            else:
                dest = work / (name + ".mp4")
                _video(_encoder(), stream(), result["record_hz"], dest)
                dest.replace(out / dest.name)
        if not preview:
            from film_series import gym_series

            gym_series(out, task, run)
        result.pop("images")
        return dict(result, width=width, trace=body or site, tail=length)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument(
        "--existing", type=Path, help="Reuse recorded runs named by environment"
    )
    parser.add_argument("--width", type=int, default=960)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    results = {}
    for task in TRACES:
        results[task] = film(
            task, args.out, args.width, preview=args.preview, existing=args.existing
        )
        print(task, results[task]["samples"], "samples", flush=True)
    if not args.preview:
        (args.out / "gym.json").write_bytes(
            (json.dumps(results, indent=2) + "\n").encode()
        )


if __name__ == "__main__":
    main()
