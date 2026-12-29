"""Record, replay and film the native MuJoCo examples for the project page."""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import h5py

from sim2hand.extract import extract
from sim2hand.mj import engine, record, render, replay
from sim2hand.render import version_path

# Supplementary cameras and a representative sample, zero-based.
ANGLES = {
    "push": ("wrist", 35),
    "insert": ("wrist", 43),
    "catch": ("basket", 38),
    "flywheel": ("face", 42),
    "orbit": ("board", 32),
    "slalom": ("bumper", 59),
    "flight": ("pilot", 47),
    "crane": ("carriage", 49),
    "dial": ("top", 28),
    "tilt": ("board", 31),
    "relay": ("finish", 28),
    "reach": ("top", 29),
}
FOLLOW = {"slalom", "flight"}


def still(src, out, task, sample):
    """Render the Studio thumbnail at its display resolution from the recorded state."""
    from PIL import Image
    from sim2hand.mj.replay import Source
    from sim2hand.mj.view import frame, renderer

    run = Source(src)
    name = "chase" if task in FOLLOW else "overview"
    spec = next(cam for cam in run.scene["cameras"] if cam["id"] == name)
    with h5py.File(run.file) as f:
        run.restore(f["samples"], sample)
    with renderer(run.model, spec["resolution"]) as gl:
        pixels, _ = frame(gl, run.model, run.data, spec)
    filename = "arm-" + task if task in ("push", "reach") else task
    Image.fromarray(pixels).save(out / (filename + ".jpg"), quality=86, optimize=True)


def inspector(out, src):
    """Export the live measuring tool and its three thumbnails from the same sample."""
    from PIL import Image
    from sim2hand.mj import snapshot

    with TemporaryDirectory(dir=out) as temp:
        shot = Path(temp) / "frame"
        snapshot(src, shot, camera="overview", frame=ANGLES["insert"][1])
        shutil.copyfile(shot / "index.html", out / "measure.html")
        for field in ("rgb", "depth", "bodies"):
            with Image.open(shot / (field + ".png")) as image:
                image.thumbnail((480, 360), Image.Resampling.LANCZOS)
                image.save(out / f"measure-{field}.webp", quality=92, method=6)


def film(out, task, width, *, studio=False):
    second, sample = ANGLES[task]
    with TemporaryDirectory(dir=out) as temp:
        base = Path(temp)
        src, rgb, movies = base / "state", base / "rgb", base / "movies"
        info = record(src, task=task, width=width)
        result = replay(src, base / "replay", mode="action")["result"]
        if not result["passed"]:
            raise RuntimeError(f"{task}: replay drift")
        info["max_abs_qpos_error"] = result["max_abs_qpos_error"]
        if not info["reached"]:
            raise RuntimeError(f"{task}: check final pose and replay before filming")
        if studio:
            still(src, out, task, sample)
            return info
        views = ["overview", second]
        if task in FOLLOW:
            views.append("chase")
        render(src, rgb, names=views, preset="reuse")
        saved = extract(rgb, movies, video=True)
        if saved["cameras"] != views or saved["samples"] != info["samples"]:
            raise RuntimeError(f"{task}: incomplete render")
        from film_series import native

        native(out, task, src, info["record_hz"])
        if task == "insert":
            inspector(out, src)
        for name in views:
            shutil.copyfile(movies / f"{name}.mp4", out / f"{task}-{name}.mp4")
        with h5py.File(version_path(rgb) / "images.hdf5", "r") as f:
            name = "chase" if task in FOLLOW else "overview"
            poster = f[f"streams/{name}/jpeg"][sample]
            (out / f"{task}.jpg").write_bytes(poster.tobytes())
        info.update(
            cameras=views,
            version=engine().__version__,
            width=width,
        )
        return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int)
    parser.add_argument(
        "--studio", action="store_true", help="Render Studio thumbnails only"
    )
    parser.add_argument("tasks", nargs="*", metavar="TASK")
    args = parser.parse_args()
    tasks = args.tasks or list(ANGLES)
    if not set(tasks) <= ANGLES.keys():
        parser.error("Choose from " + ", ".join(ANGLES))
    args.out.mkdir(parents=True, exist_ok=True)
    if args.studio:
        for task in tasks:
            film(args.out, task, args.width or 640, studio=True)
            print(task, flush=True)
        return
    index = args.out / "native.json"
    results = json.loads(index.read_bytes()) if args.tasks and index.exists() else {}
    for task in tasks:
        results[task] = film(args.out, task, args.width or 960)
        print(task, results[task], flush=True)
    results = {name: results[name] for name in ANGLES if name in results}
    index.write_bytes((json.dumps(results, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
