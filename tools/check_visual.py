"""Negative controls on *decoded* real calibration frames. Never edit an episode."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import h5py
import numpy as np

from sim2hand.geometry import alignment, marker, project, camera_pose
from sim2hand.inspect import decode, require
from sim2hand.bench import read
from sim2hand.adapters.isaac.desk import training_views
from sim2hand.render import inspect_render, version_path
from sim2hand.storage import write_json


def audit(path):
    data = inspect_render(path)
    version = version_path(path)
    info = json.loads((version / "index.json").read_text(encoding="utf-8"))
    scene = json.loads((version / "episode/manifest.json").read_text(encoding="utf-8"))[
        "scene"
    ]
    if not scene["diagnostic"]:
        raise ValueError("Requires a calibration episode with a marker")
    observations = {}
    expected = {}
    sizes = {}
    with (
        h5py.File(version / "episode/trajectory.hdf5", "r") as src,
        h5py.File(version / "images.hdf5", "r") as f,
    ):
        for spec in info["recipe"]["cameras"]:
            name = spec["id"]
            sizes[name] = tuple(spec["resolution"])
            measured = []
            targets = []
            for j, blob in enumerate(f["observations/images/" + name]):
                center = marker(decode(blob, tuple(spec["resolution"])))
                measured.append([np.nan, np.nan] if center is None else center)
                mount = dict(zip(scene["mounts"], src["samples/mounts"][j]))
                targets.append(
                    project(
                        src["samples/objects"][
                            j, scene["objects"].index("Calibration"), :3
                        ],
                        camera_pose(spec, mount),
                        spec,
                    )
                )
            observations[name] = np.array(measured)
            expected[name] = np.array(targets)
    failures = {}
    reassigned = {}
    for name, series in observations.items():
        trials = {
            "early": np.roll(series, -1, axis=0),
            "late": np.roll(series, 1, axis=0),
        }
        if name in ("left", "right"):
            trials["swapped"] = observations["right" if name == "left" else "left"]
        for label, trial in trials.items():
            try:
                alignment(trial, expected[name], sizes[name])
            except ValueError as exc:
                failures[name + "_" + label] = str(exc)
                if label == "swapped":
                    other = "right" if name == "left" else "left"
                    corrected = alignment(trial, expected[other], sizes[other])
                    reassigned[name] = dict(
                        agrees_with=other,
                        best_lag=corrected["best_lag"],
                        p95_px=corrected["p95_px"],
                    )
            else:
                raise AssertionError(
                    f"{name} {label} negative control unexpectedly accepted"
                )
    return dict(
        render_id=data["render_id"],
        positive=data["checks"],
        rejected=failures,
        opposite_mount=reassigned,
    )


def audit_pair(online, serial):
    """Require the exact same diagnostic episode, field of view and image quality."""
    roots = dict(online=Path(online), serial=Path(serial))
    views = {}
    shared = None
    for mode, path in roots.items():
        v = version_path(path)
        header = read(v / "index.json")["recipe"]
        meta = read(v / "episode/manifest.json")
        scene = meta["scene"]
        require(
            (scene["profile"], scene["asset"]["kind"])
            in (
                ("cartesian_desk_1", "procedural"),
                ("panda_handover_1", "franka_description"),
            )
            and scene["diagnostic"]
            and meta["samples"] == 57,
            "Use the full Panda or Cartesian calibration episode",
        )
        width, height = header["cameras"][0]["resolution"]
        require(
            header["mode"] == mode
            and header["cameras"]
            == scene["cameras"]
            == training_views(scene["variant"], width),
            "Unexpected camera configuration or render strategy",
        )
        key = {
            k: header[k] for k in ("source", "quality", "graphics", "isaac", "cameras")
        }
        require(
            shared is None or key == shared,
            "Calibration sources or image settings differ",
        )
        shared = key
        result = audit(path)
        require(
            len(result["rejected"]) == 8
            and all(m["decoded"] == 57 for m in result["positive"].values()),
            "Incomplete diagnostic checks",
        )
        views[mode] = result
    return dict(
        schema="s2h.calibration.v1",
        width=width,
        height=height,
        trajectory_sha256=meta["trajectory_sha256"],
        settings=shared,
        views=views,
    )


def archive_check(path):
    """Recompute centroids, projections, lags and both wrist swaps from original JPEGs."""
    with TemporaryDirectory() as temp, ZipFile(path) as z:
        root = Path(temp)
        expected = json.loads(z.read("summary.json"))
        safe = {"summary.json"}
        for mode in ("online", "serial"):
            token = expected["views"][mode]["render_id"]
            require(
                len(token) == 64 and all(c in "0123456789abcdef" for c in token),
                "Bad render ID",
            )
            safe.add(mode + "/render.json")
            for filename in (
                "images.hdf5",
                "index.json",
                "episode/manifest.json",
                "episode/trajectory.hdf5",
            ):
                safe.add(f"{mode}/versions/{token}/{filename}")
        require(
            set(z.namelist()) == safe
            and len(z.namelist()) == len(safe)
            and sum(f.file_size for f in z.infolist()) < 96 * 1024**2,
            "Unexpected calibration archive",
        )
        z.extractall(root)
        actual = audit_pair(root / "online", root / "serial")
        require(
            all(actual[k] == expected[k] for k in actual if k != "views"),
            "Calibration identity mismatch",
        )
        for mode, values in actual["views"].items():
            previous = expected["views"][mode]
            require(
                values["render_id"] == previous["render_id"]
                and set(values["rejected"]) == set(previous["rejected"]),
                "Negative control mismatch",
            )
            for cam, stream in values["positive"].items():
                a = stream["alignment"]
                b = previous["positive"][cam]["alignment"]
                require(
                    a["ids"] == b["ids"]
                    and a["best_lag"] == b["best_lag"] == 0
                    and np.isclose(a["p95_px"], b["p95_px"], rtol=0, atol=1e-4),
                    f"{mode}/{cam} reprojection mismatch",
                )
                print(
                    mode,
                    cam,
                    a["eligible"],
                    "motion samples, P95",
                    round(a["p95_px"], 4),
                    "px",
                )
        print(
            "Checked 342 decoded images and 16 negative controls at",
            actual["width"],
            "x",
            actual["height"],
        )
        return actual


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.path.suffix.lower() == ".zip":
        result = archive_check(args.path)
    else:
        result = audit(args.path)
        print(json.dumps(result["rejected"], indent=2))
    if args.out:
        require(
            args.out.suffix.lower() == ".json"
            and args.out.resolve() != args.path.resolve(),
            "Choose a separate JSON file",
        )
        write_json(args.out, result)
