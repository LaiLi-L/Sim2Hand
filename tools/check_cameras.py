"""Exercise every native task and verify two paths to a three-view export."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from sim2hand.inspect import require
from sim2hand.mj.models import engine
from sim2hand.mj.record import record
from sim2hand.mj.replay import replay
from sim2hand.mj.view import render
from sim2hand.render import inspect_render, version_path
from sim2hand.tasks import TASKS


def check(out, *, images=True):
    print("MuJoCo", engine().__version__, flush=True)
    for name in TASKS:
        source = out / name
        rec = record(source, task=name, width=320)
        require(rec["reached"], f"{name}: task goal missed")
        for mode in ("state", "action"):
            result = replay(source, out / (name + "-" + mode), mode=mode)["result"]
            require(
                result["passed"] and result["max_abs_qpos_error"] == 0,
                f"{name}: {mode} replay mismatch",
            )
        print(name, rec["controls"], rec["samples"], "OK", flush=True)
        if name == "flight":
            views = list(reversed(rec["cameras"]))
            samples = rec["samples"]
    if not images:
        return
    require(len(views) >= 3, "Expected at least three flight cameras")
    views = views[:3]
    for mode in ("serial", "auto"):
        path = out / mode
        run = render(out / "flight", path, preset=mode, names=views, width=160)
        report = inspect_render(path)
        require(
            report["cameras"] == views and report["decoded"] == 3 * samples,
            "Incomplete multi-camera render",
        )
        print(mode, views, run["decoded"], round(run["duration_s"], 3), flush=True)
    with (
        h5py.File(version_path(out / "serial") / "images.hdf5", "r") as a,
        h5py.File(version_path(out / "auto") / "images.hdf5", "r") as b,
    ):
        for name in views:
            for column in ("sample_id", "control_id", "segment", "pose"):
                key = "streams/" + name + "/" + column
                np.testing.assert_array_equal(a[key][:], b[key][:])
            key = "observations/images/" + name
            first, second = a[key], b[key]
            for i in range(samples):
                require(
                    np.array_equal(first[i], second[i]),
                    f"{name}: pixel stream differs at {i}",
                )
    print("Verified", len(views) * samples, "matching JPEGs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--no-images", action="store_true")
    args = p.parse_args()
    with TemporaryDirectory(prefix="s2h-cameras-") as folder:
        check(Path(folder), images=not args.no_images)
