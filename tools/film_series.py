"""Build the per-frame charts for the project page from recorded state."""

import argparse
import json
from pathlib import Path
import re

import h5py
import numpy as np

from sim2hand.episode import metadata
from sim2hand.task_search import index
from film_panda import checked

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "const S2H_SERIES = "


def save(out, task, values, hz, breaks=()):
    """Only numeric samples and segment boundaries are shipped on the page."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.all(np.isfinite(values)):
        raise ValueError(f"Missing samples for {task}")
    path = out / "series.js"
    previous = {}
    if path.exists():
        source = path.read_text(encoding="utf-8")
        previous = json.loads(source.removeprefix(PREFIX).strip().removesuffix(";"))
    previous.setdefault(task, {}).update(
        hz=hz, values=np.round(values, 3).tolist(), breaks=list(breaks)
    )
    write_charts(path, previous)


def write_charts(path, previous):
    lines = []
    search = index()
    for name, row in sorted(previous.items()):
        if not re.fullmatch(r"[\w-]+", name, re.ASCII):
            raise ValueError("Unknown task name")
        row["search"] = search["panda" if name == "Handover" else name]
        body = json.dumps(
            row, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).replace("<", "\\u003c")
        lines.append(f'  "{name}":{body}')
    path.write_bytes((PREFIX + "{\n" + ",\n".join(lines) + "\n};\n").encode())


def native_value(task, d):
    """Value for one restored state, in the units indicated by the chart."""
    from sim2hand.mj.models import GOAL
    from sim2hand.mj.record import score
    from sim2hand.mj.feedback import reference

    if task == "push":
        return 1000 * np.linalg.norm(d.body("puck").xpos[:2] - GOAL)
    if task == "reach":
        return 1000 * np.linalg.norm(d.site("tip").xpos[:2] - GOAL)
    if task == "insert":
        return 1000 * d.body("key").xpos[2]
    if task == "catch":
        return 1000 * d.body("tray").xpos[0]
    if task == "dial":
        return -np.degrees(d.joint("dial").qpos[0])
    if task == "tilt":
        return 1000 * score(task, d)["goal_distance_m"]
    if task == "relay":
        return score(task, d)["tipped"]
    if task == "flight":
        return 1000 * d.body("quadrotor").xpos[2]
    if task == "slalom":
        return 1000 * d.body("rover").xpos[1]
    if task == "crane":
        return np.degrees(d.joint("sway").qpos[0])
    if task == "flywheel":
        return abs(np.degrees(d.qpos[0] % (2 * np.pi) - np.pi))
    if task == "orbit":
        return 1000 * np.linalg.norm(d.qpos[2:4] - reference(d.time)[0])
    raise ValueError(task)


def native(out, task, state, hz):
    from sim2hand.mj.replay import Source

    src = Source(state)
    values = []
    with h5py.File(src.file) as f:
        for k in range(src.meta["samples"]):
            src.restore(f["samples"], k)
            values.append(native_value(task, src.data))
    save(out, task, values, hz)


def gym_series(out, task, run):
    result = json.loads((run / "result.json").read_bytes())
    with h5py.File(run / "state/trajectory.hdf5") as f:
        q = f["samples/q"][:]
        edges = (np.flatnonzero(np.diff(f["samples/segment"][:])) + 1).tolist()
        if task == "Reacher-v5":
            with np.load(run / "transitions.npz", allow_pickle=False) as transitions:
                observations = transitions["next_observation"][f["samples/source"][:]]
            values = 1000 * np.linalg.norm(observations[:, -2:], axis=-1)
        elif task == "InvertedDoublePendulum-v5":
            values = 1000 * q[:, 0]
        elif task == "Swimmer-v5":
            values = 1000 * (q[:, 0] - f["initial/q"][0, 0])
        else:
            raise ValueError(task)
    if len(values) != result["samples"]:
        raise ValueError(task)
    save(out, task, values, result["record_hz"], edges)


def object_series(out, task, folder, body, hz):
    meta = metadata(folder)
    with h5py.File(folder / "trajectory.hdf5") as f:
        coords = f["samples/objects"][:]
        names = meta["scene"]["objects"]
        z = coords[:, names.index(body), 2].copy()
        if task == "tower":
            amber = coords[:, names.index("Amber"), 2]
            z = np.maximum(z, amber)
        if (
            len(z) != meta["samples"]
            or abs(meta["plan"]["requested"]["record_hz"] - hz) > 1e-7
        ):
            raise ValueError(f"Recording does not match {task}")
    save(out, task, 1000 * (z - z[0]), hz)


def handover(out):
    page = (ROOT / "docs/results/panda/showcase.html").read_text(encoding="utf-8")
    source = re.search(r'<script id="data"[^>]*>(.*?)</script>', page, re.S)
    frames = json.loads(source[1])["frames"]
    if len(frames) != 100 or any(k != f["id"] for k, f in enumerate(frames)):
        raise ValueError("Use the recorded 100-frame handover")
    save(out, "Handover", [f["height"] for f in frames], 5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "docs/media/tasks")
    parser.add_argument("--gallery", type=Path, action="append", default=[])
    parser.add_argument("--tower", type=Path)
    parser.add_argument("--desk", type=Path)
    parser.add_argument("--handover", action="store_true")
    parser.add_argument(
        "--index", action="store_true", help="Refresh the embedded task search terms"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for directory in args.gallery:
        for task, state, body, hz in checked(directory, args.out.parent):
            object_series(args.out, task, state, body, hz)
    if args.tower:
        object_series(args.out, "tower", args.tower, "Teal", 15)
    if args.desk:
        object_series(args.out, "desk", args.desk, "Target", 5)
    if args.handover:
        handover(args.out)
    if args.index:
        file = args.out / "series.js"
        source = file.read_text(encoding="utf-8").removeprefix(PREFIX)
        write_charts(file, json.loads(source.strip().removesuffix(";")))


if __name__ == "__main__":
    main()
