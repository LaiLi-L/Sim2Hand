"""Independent checks of motion, camera identity and pixel differences in paired runs."""

from __future__ import annotations
import csv
from pathlib import Path

import h5py
import numpy as np

from .bench import read
from .geometry import angle_deg
from .inspect import decode, require
from .render import inspect_render, version_path
from .storage import write_json


def trace(folder):
    folder = Path(folder)
    cap = read(folder / "capture.json")
    return cap["result"], np.load(
        folder / "logs" / Path(cap["jobdir"]).name / "trace.npy", allow_pickle=False
    )


def panda_differences(x, y):
    """Compare per-arm joint types, both free poses and every 120 Hz contact."""
    from .adapters.isaac.handover import UNITS, evaluate

    require(
        x.shape == y.shape and x.ndim == 2 and x.shape[1] == 70, "Panda trace layout"
    )
    a, b = evaluate(x), evaluate(y)
    joints = abs(x[:, 18:36] - y[:, 18:36])
    rad = np.asarray(UNITS) == "rad"
    arm = float(joints[:, rad].max())
    fingers = float(joints[:, ~rad].max())
    u, v = (r[:, 36:50].reshape(-1, 2, 7) for r in (x, y))
    distances = np.linalg.norm(u[:, :, :3] - v[:, :, :3], axis=2)
    q, r = u[:, :, 3:], v[:, :, 3:]
    norms = [np.linalg.norm(p, axis=2) for p in (q, r)]
    require(
        all(np.all(np.abs(n - 1) < 0.001) for n in norms),
        "Non-unit Panda object quaternion",
    )
    dot = np.sum(q * r, axis=2) / norms[0] / norms[1]
    angles = np.degrees(2 * np.arccos(np.clip(abs(dot), 0, 1)))
    diff = np.flatnonzero(np.any(x[:, 50:] != y[:, 50:], axis=1))
    exact = np.array_equal(x[:, :18], y[:, :18])
    result = dict(
        commands_exact=bool(exact),
        joints_max_rad=arm,
        joints_max_m=fingers,
        objects_max_m=float(distances.max()),
        objects_max_deg=float(angles.max()),
        final_position_drift_m=float(distances[-1].max()),
        final_rotation_drift_deg=float(angles[-1].max()),
        events_exact=not len(diff),
        events_differ_at=diff.tolist(),
        success_pair=[a["success"], b["success"]],
    )
    result["pass"] = bool(
        all(result["success_pair"])
        and exact
        and not len(diff)
        and arm <= 0.005
        and fingers <= 0.001
        and distances.max() <= 0.001
        and angles.max() <= 0.5
    )
    return result


def compare_motion(reference, candidate):
    a, x = trace(reference)
    b, y = trace(candidate)
    if x.ndim == 2 and x.shape[1] == 70:
        from .adapters.isaac.handover import PROFILE

        r = read(Path(reference) / "manifest.json")["scene"]
        s = b.get("bare_scene") or read(Path(candidate) / "manifest.json")["scene"]
        require(
            r["profile"] == PROFILE
            and r == s
            and len(x) == a["controls"] == b["controls"],
            "Mismatched Panda scenes or controls",
        )
        result = panda_differences(x, y)
        result.update(
            steps=a["physical_steps"],
            controls=len(x),
            physical_steps_delta=b["physical_steps"] - a["physical_steps"],
        )
        result["pass"] &= (
            result["physical_steps_delta"] == 0 and result["steps"] == len(x) * 2
        )
        return result
    require(
        x.shape == y.shape and len(x) > 0 and x.shape[1] == 30,
        "Control counts or trace layout differ",
    )
    require(np.isfinite(x).all() and np.isfinite(y).all(), "Non-finite host trace")
    q, r = x[:, 23:27], y[:, 23:27]
    ratio = (
        np.sum(q * r, axis=1) / np.linalg.norm(q, axis=1) / np.linalg.norm(r, axis=1)
    )
    result = dict(
        steps=a["physical_steps"],
        controls=a["controls"],
        physical_steps_delta=b["physical_steps"] - a["physical_steps"],
        commands_exact=bool(np.array_equal(x[:, :10], y[:, :10])),
        joints_max_m=float(abs(x[:, 10:20] - y[:, 10:20]).max()),
        cube_max_m=float(np.linalg.norm(x[:, 20:23] - y[:, 20:23], axis=1).max()),
        cube_max_deg=float(np.degrees(2 * np.arccos(np.clip(abs(ratio), 0, 1))).max()),
        final_position_drift_m=float(np.linalg.norm(x[-1, 20:23] - y[-1, 20:23])),
        final_rotation_drift_deg=angle_deg(q[-1], r[-1]),
        events_exact=bool(np.array_equal(x[:, 27:], y[:, 27:])),
        events_differ_at=np.where(np.any(x[:, 27:] != y[:, 27:], axis=1))[0].tolist(),
        success_pair=[a["success"], b["success"]],
    )
    result["pass"] = (
        result["physical_steps_delta"] == 0
        and result["commands_exact"]
        and result["events_exact"]
        and (
            result["cube_max_deg"] <= 0.5
            and result["joints_max_m"] <= 0.001
            and result["cube_max_m"] <= 0.001
        )
    )
    return result


def _mae(a, b):
    return float(np.mean(np.abs(a - b)))


def compare_images(one, two, csv_path):
    left, right = version_path(one), version_path(two)
    ia, ib = read(left / "index.json"), read(right / "index.json")
    for key in ("quality", "cameras", "graphics", "isaac"):
        require(
            ia["recipe"][key] == ib["recipe"][key],
            f"Different {key} in compared images",
        )
    checks = {}
    with (
        h5py.File(left / "images.hdf5", "r") as f,
        h5py.File(right / "images.hdf5", "r") as g,
        Path(csv_path).open("w", encoding="utf-8", newline="") as out,
    ):
        writer = csv.writer(out)
        writer.writerow(
            [
                "camera",
                "sample_id",
                "mae_rgb8",
                "max_channel_difference",
                "previous_mae",
                "next_mae",
                "candidate_previous_mae",
                "candidate_next_mae",
            ]
        )
        for camera in ia["recipe"]["cameras"]:
            name = camera["id"]
            a, b = f["streams/" + name], g["streams/" + name]
            for key in ("sample_id", "segment", "control_id"):
                require(np.array_equal(a[key][:], b[key][:]), f"Unpaired {name} {key}")
            size = tuple(camera["resolution"])

            def image(ds, k):
                return decode(ds["jpeg"][k], size).astype(np.int16)

            n = len(a["jpeg"])
            prev = None
            after = None
            cur = image(b, 0)
            means = []
            adjacent = []
            wins = 0
            maximum = 0
            for k in range(n):
                target = image(a, k)
                nxt = image(b, k + 1) if k + 1 < n else None
                delta = abs(cur - target)
                zero = float(delta.mean())
                channel = int(delta.max())
                means.append(zero)
                maximum = max(maximum, channel)
                minus = _mae(target, prev) if prev is not None else None
                plus = _mae(target, nxt) if nxt is not None else None
                before = after
                after = _mae(cur, nxt) if nxt is not None else None
                if before is not None and after is not None:
                    # Publish both neighbour distances so readers can reconstruct the denominator.
                    if min(before, after) > 0.5:
                        adjacent.append([minus, zero, plus])
                        wins += int(zero < min(minus, plus))
                writer.writerow(
                    [
                        name,
                        int(a["sample_id"][k]),
                        zero,
                        channel,
                        minus,
                        plus,
                        before,
                        after,
                    ]
                )
                prev, cur = cur, nxt
            checks[name] = dict(
                n=n,
                mae=float(np.mean(means)),
                worst_sample=int(np.argmax(means)),
                worst_mae=max(means),
                p95_mae=float(np.percentile(means, 95)),
                peak_channel=maximum,
                distinguishable=len(adjacent),
                zero_lag_nearest=wins,
                lag_medians=np.median(adjacent, axis=0).tolist() if adjacent else None,
            )
    return checks


def verify_pair(pair, protocol=None):
    pair = Path(pair)
    runs = {key: read(pair / key / "attempt.json") for key in "ABCDEF"}
    require(all(r["status"] == "complete" for r in runs.values()), "Incomplete run")
    checks = {}
    for k in "BCD":
        checks["A-" + k] = compare_motion(pair / "A/state", pair / k / "state")
    checks["B-C"] = compare_motion(pair / "B/state", pair / "C/state")
    source = read(pair / "C/state/manifest.json")["trajectory_sha256"]
    if protocol is not None and protocol["scene"] == "panda_handover_1":
        from .adapters.isaac.handover import evaluate, scripted

        scene = read(pair / "C/state/manifest.json")["scene"]
        require(
            scene["asset"] == protocol["asset"]
            and scene["profile"] == protocol["scene"],
            "Different Panda asset",
        )
        expected = np.stack([scripted(k) for k in range(protocol["steps"])])
        for group in "ABCD":
            _, data = trace(pair / group / "state")
            require(
                np.array_equal(data[:, :18], expected)
                and evaluate(data)["transfers"] == runs[group]["transfers"],
                "Unaudited commands or transfers",
            )
    require(
        runs["E"]["source_sha256"] == source == runs["F"]["source_sha256"],
        "Different source for E/F",
    )
    rgb = {}
    for k in "ABEF":
        if protocol is not None:
            recipe = read(version_path(pair / k / "rgb") / "index.json")["recipe"]
            require(
                recipe["cameras"] == protocol["cameras"]
                and recipe["quality"] == protocol["quality"]
                and recipe["mode"]
                == {"A": "online", "B": "online", "E": "serial", "F": "parallel"}[k],
                f"{k} camera, quality or execution mode differs from protocol",
            )
        report = inspect_render(pair / k / "rgb")
        require(
            report["render_id"] == runs[k]["render_id"]
            and report["decoded"] == runs[k]["decoded"],
            "Image report mismatch",
        )
        require(
            report["decoded"] == 3 * runs["A"]["samples"] and not report["missed"],
            "Missing RGB",
        )
        require(not report["missing_ticks"], "Missing physics ticks")
        risk = read(version_path(pair / k / "rgb") / "episode/manifest.json")
        require(
            risk["trajectory_sha256"]
            == read(pair / (k if k in "AB" else "C") / "state/manifest.json")[
                "trajectory_sha256"
            ],
            "Image source does not match run",
        )
        rgb[k] = report["checks"]
    comparisons = {}
    for a, b in ("AE", "BE", "AB", "EF"):
        comparisons[a + "-" + b] = compare_images(
            pair / a / "rgb", pair / b / "rgb", pair / f"pixels-{a}-{b}.csv"
        )
    result = dict(
        scope="same commands and quality settings, validated streams; pixel differences are descriptive",
        motion=checks,
        streams=rgb,
        pixels=comparisons,
        source_sha256=source,
        matched=all(
            pair_check["pass"] and all(pair_check["success_pair"])
            for pair_check in checks.values()
        ),
    )
    write_json(pair / "quality.json", result)
    return result
