"""Compare three live views to one reusable product, at fixed preview cadence.

Both modes include startup, capture, rendering and publication. The preview
protocol runs 3,600 controls with a 15 Hz viewport. The headless protocol runs
1,200 controls and finishes deferred RGB in the same process. The evidence
directory contains the portable numerical results for one protocol.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time

import h5py
import numpy as np

from sim2hand import __version__
from sim2hand.adapters.isaac.desk import CAMS, training_views
from sim2hand.adapters.isaac.handover import evaluate
from sim2hand.bench import capture_metrics, wait_for_idle
from sim2hand.config import Config
from sim2hand.doctor import budget
from sim2hand.episode import metadata
from sim2hand.inspect import decode, require
from sim2hand.render import inspect_render, render, version_path
from sim2hand.storage import digest, write_json
from sim2hand.telemetry import Monitor
from sim2hand.workflow import collect

STEPS = 3600
VIEWS = ("high", "left", "right")
HEADLESS_STEPS = 1200
MODES = ("live", "reuse")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_device(root):
    wait_for_idle()
    return budget(
        root,
        None,
        reserve_mib=1500,
        disk_mib=2048,
        allow_clients=os.getenv("S2H_IDLE_DESKTOP_CLIENTS", "").split(","),
    )


def run(folder, mode, seed, *, headless=False):
    """Run without a rendered cache. No retries or warm-up runs inside the clock."""
    device = check_device(folder.parent)
    gpu = device["gpu"][0]
    live = mode == "live"
    folder.mkdir()
    steps = HEADLESS_STEPS if headless else STEPS
    samples = steps // 12
    finish = headless and not live
    state = folder / "state"
    rgb = (state if finish else folder) / "rgb"
    cfg = Config(
        preset="minimal" if headless else "low-vram",
        preview_fps=0 if headless else 15,
        cameras=dict.fromkeys(CAMS, "live") if live else None,
    )
    runtime = dict(timeout=3600, reserve=1500, disk=2048)
    monitor = Monitor(folder / "device.csv", gpu["uuid"])
    with monitor:
        t0 = time.perf_counter_ns()
        host = collect(
            state,
            config=cfg,
            steps=steps,
            width=320,
            variant="panda",
            fixed_preview=not headless,
            finish="reuse" if finish else None,
            seed=seed,
            **runtime,
        )
        t1 = time.perf_counter_ns()
        job = (
            read(rgb / "last-run.json")
            if finish
            else render(
                state,
                rgb,
                preset="serial" if live else "reuse",
                online=live,
                force=True,
                **runtime,
            )
        )
        t2 = time.perf_counter_ns()
    if finish:
        # The output stage runs inside collect. Charge startup and shutdown to capture.
        t1 = t2 - round(job["duration_s"] * 1e9)
    require(not monitor.problem and monitor.readings > 10, "Missing device trace")
    workers = [x["worker"] for x in job["stages"] if "worker" in x]
    require(len(workers) == (0 if live else 1), "Unexpected offline workers")
    result = capture_metrics(state, host)
    require(
        result["success"]
        and not result["missed"]
        and not result["missing_ticks"]
        and result["physical_steps"] == 2 * steps
        and result["samples"] == samples
        and result["viewport_calls"] == (0 if headless else steps // 4)
        and (headless or result["viewport_events"] > 0)
        and result["training_products"] == (3 if live else 0),
        "Mismatched workload",
    )
    require(
        metadata(state)["scene"]["cameras"] == training_views("panda", 320),
        "Unexpected camera configuration",
    )
    report = inspect_render(rgb)
    require(
        report["cameras"] == list(VIEWS)
        and report["decoded"] == 3 * samples
        and job["decoded"] == 3 * samples,
        "Incomplete render",
    )
    if workers:
        worker = workers[0]["result"]
        products = worker["training_products"]
        require(
            workers[0].get("in_session", False) == finish
            and len(products) == 1
            and [p["camera_ids"][0] for p in worker["passes"]] == list(VIEWS)
            and all(p["training_products"] == products for p in worker["passes"])
            and worker["product_events"][products[0]] >= 3 * samples,
            "Expected three passes sharing one product",
        )
    trace = np.load(Path(host["jobdir"]) / "trace.npy", allow_pickle=False)
    require(
        len(trace) == steps and np.all(np.isfinite(trace)), "Incomplete control log"
    )
    row = dict(
        mode=mode,
        seed=seed,
        sim2hand=__version__,
        isaac=device["isaac_version"],
        gpu=gpu["name"],
        driver=gpu["driver"],
        total_mib=gpu["total_mib"],
        graphics=host["graphics"],
        headless=headless,
        in_session=finish,
        controls=steps,
        images=job["decoded"],
        sim_s=result["sim_s"],
        steps=result["physical_steps"],
        previews=result["viewport_calls"],
        training_products=result["training_products"],
        offline_products=len(workers),
        synchronous=bool(workers and worker.get("synchronous", False)),
        p95_ms=result["p95_ms"],
        capture_s=(t1 - t0) / 1e9,
        output_s=(t2 - t1) / 1e9,
        total_s=(t2 - t0) / 1e9,
        peak_mib=monitor.peak,
        readings=monitor.readings,
        max_gap_ms=monitor.max_gap,
        trace_sha256=hashlib.sha256(trace.tobytes()).hexdigest(),
    )
    write_json(folder / "summary.json", row)
    return row


def compare(path, *, headless=False):
    """Require equal commands, state, contacts, source IDs, camera models and image settings."""
    samples = (HEADLESS_STEPS if headless else STEPS) // 12
    roots = [
        version_path(path / "live/rgb"),
        version_path(path / "reuse" / ("state/rgb" if headless else "rgb")),
    ]
    recipes = [read(p / "index.json")["recipe"] for p in roots]
    for key in ("cameras", "quality", "graphics", "isaac"):
        require(recipes[0][key] == recipes[1][key], "Different " + key)
    with (
        h5py.File(roots[0] / "episode" / "trajectory.hdf5", "r") as a,
        h5py.File(roots[1] / "episode" / "trajectory.hdf5", "r") as b,
    ):
        keys = {
            "commands": (
                "action",
                "pre_q",
                "post_q",
                "control_id",
                "physics_step",
                "tick",
                "time",
            ),
            "samples": (
                "q",
                "mounts",
                "objects",
                "root",
                "sample_id",
                "tick",
                "physics_step",
                "control_id",
            ),
        }
        for group, fields in keys.items():
            for name in fields:
                k = group + "/" + name
                require(np.array_equal(a[k][:], b[k][:]), "Different " + k)
    differences = []
    with (
        h5py.File(roots[0] / "images.hdf5", "r") as a,
        h5py.File(roots[1] / "images.hdf5", "r") as b,
    ):
        for camera in VIEWS:
            for field in ("sample_id", "control_id", "segment"):
                k = "streams/" + camera + "/" + field
                require(np.array_equal(a[k][:], b[k][:]), "Different " + k)
            key = "observations/images/" + camera
            left, right = a[key], b[key]
            ids = a["streams/" + camera + "/control_id"][:]
            require(
                len(left) == len(right) == len(ids) == samples, "Different frame counts"
            )
            for i in range(samples):
                x = decode(left[i], (320, 240))
                y = decode(right[i], (320, 240))
                delta = np.abs(x.astype(np.int16) - y)
                differences.append(
                    (camera, i, int(ids[i]), float(delta.mean()), int(delta.max()))
                )
    return differences


def analyze(rows):
    require(len(rows) % 2 == 0 and 2 <= len(rows) <= 40, "Incomplete set of pairs")
    reference = rows[0]
    headless = reference.get("headless", False)
    steps = HEADLESS_STEPS if headless else STEPS
    pairs = []
    for i in range(0, len(rows), 2):
        a, b = rows[i : i + 2]
        require(
            [a["mode"], b["mode"]] == list(MODES[:: 1 if (i // 2) % 2 == 0 else -1]),
            "Trial order differs",
        )
        for row in (a, b):
            live = row["mode"] == "live"
            require(
                all(
                    row[k] == reference[k]
                    for k in (
                        "sim2hand",
                        "isaac",
                        "gpu",
                        "driver",
                        "total_mib",
                        "graphics",
                    )
                ),
                "Mixed hardware or software",
            )
            require(
                row.get("headless", False) == headless
                and row.get("in_session", False) == (headless and not live)
                and row["controls"] == steps
                and row["seed"] == 1 + i // 2
                and row["images"] == steps // 4
                and row["steps"] == 2 * steps
                and row["previews"] == (0 if headless else steps // 4)
                and row["training_products"] == (3 if live else 0)
                and row["offline_products"] == (0 if live else 1)
                and abs(row["sim_s"] - steps / 60) < 1e-4
                and 0 < row["peak_mib"] <= row["total_mib"]
                and row["readings"] > 10
                and 0 < row["p95_ms"] < math.inf
                and 0 < row["max_gap_ms"] < math.inf
                and row["capture_s"] > 0
                and row["output_s"] > 0
                and abs(row["total_s"] - row["capture_s"] - row["output_s"]) < 1e-6,
                "Invalid trial",
            )
        require(
            a["trace_sha256"] == b["trace_sha256"] and a["seed"] == b["seed"],
            "Control, pose or contact mismatch",
        )
        pairs.append({r["mode"]: r for r in (a, b)})
    summary = {}
    for key in ("total_s", "peak_mib", "p95_ms"):
        summary[key] = {
            m: statistics.median(pair[m][key] for pair in pairs) for m in MODES
        }
        summary[key]["paired_change_pct"] = statistics.median(
            100 * (pair["reuse"][key] / pair["live"][key] - 1) for pair in pairs
        )
    return summary


def timings(folder, steps=STEPS):
    """Preserve relative times and device peaks without machine IDs or calendar dates."""
    paths = list((folder / "state/logs").glob("capture-*/controls.csv"))
    require(len(paths) == 1, "Expected one capture log")
    with paths[0].open(encoding="utf-8") as stream:
        controls = list(csv.DictReader(stream))
    require(
        [int(r["control_id"]) for r in controls] == list(range(steps)),
        "Invalid control IDs",
    )
    with (folder / "device.csv").open(encoding="utf-8") as stream:
        device = list(csv.DictReader(stream))
    starts = np.array([int(r["begin_ns"]) for r in controls], dtype=np.int64)
    ticks = np.array([int(r["monotonic_ns"]) for r in device], dtype=np.int64)
    memory = np.array([float(r["device_mib"]) for r in device])
    return {
        "control_ns": starts - starts[0],
        "device_ns": ticks - ticks[0],
        "device_mib": memory,
    }


def verify_timings(trial, data):
    starts, ticks, memory = (
        data[key] for key in ("control_ns", "device_ns", "device_mib")
    )
    require(
        starts.shape == (trial["controls"],)
        and ticks.shape == memory.shape == (trial["readings"],)
        and starts.dtype == ticks.dtype == np.int64
        and memory.dtype == np.float64
        and starts[0] == ticks[0] == 0
        and (np.diff(starts) > 0).all()
        and (np.diff(ticks) > 0).all()
        and (memory > 0).all(),
        "Invalid time series",
    )
    # The monitor starts just before the timer and stops just after it.
    # Its first and last polls should span the entire job in either mode.
    require(starts[-1] <= trial["capture_s"] * 1e9, "Counters outside run")
    require(
        abs(ticks[-1] / 1e9 - trial["total_s"]) <= 1,
        "Device samples do not span the timed run",
    )
    require(
        float(memory.max()) == trial["peak_mib"]
        and float(np.diff(ticks).max()) / 1e6 == trial["max_gap_ms"]
        and abs(float(np.percentile(np.diff(starts) * 1e-6, 95)) - trial["p95_ms"])
        < 1e-8,
        "Measured peak, sample gap or control interval differs",
    )


def verify_motion(trial, trace):
    """Check the two grippers, both objects and every contact at the control rate."""
    require(
        trace.shape == (trial["controls"], 70)
        and trace.dtype.kind == "f"
        and hashlib.sha256(trace.tobytes()).hexdigest() == trial["trace_sha256"],
        "Different command or contact trace",
    )
    require(evaluate(trace)["success"], "Incomplete handover")


def summarize(out, count):
    target = out / "evidence"
    target.mkdir(exist_ok=True)
    rows = []
    traces = {}
    with (target / "frames.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "trial",
                "camera",
                "sample_id",
                "control_id",
                "mae_rgb_255",
                "max_abs_rgb_255",
            ]
        )
        for i in range(count):
            pair = out / str(i + 1)
            for mode in MODES[:: 1 if i % 2 == 0 else -1]:
                rows.append(read(pair / mode / "summary.json"))
                data = timings(pair / mode, rows[-1]["controls"])
                verify_timings(rows[-1], data)
                traces.update({f"pair{i + 1}_{mode}_{k}": v for k, v in data.items()})
                paths = list((pair / mode / "state/logs").glob("capture-*/trace.npy"))
                require(len(paths) == 1, "Expected one motion trace")
                trace = np.load(paths[0], allow_pickle=False)
                verify_motion(rows[-1], trace)
                # Repeated motions share a single array in the published bundle.
                traces["motion_" + rows[-1]["trace_sha256"]] = trace
            for record in compare(pair, headless=rows[-1].get("headless", False)):
                writer.writerow((i + 1, *record))
    result = analyze(rows)
    np.savez_compressed(target / "timings.npz", **traces)
    files = {name: digest(target / name) for name in ("timings.npz", "frames.csv")}
    write_json(target / "trials.json", dict(trials=rows, medians=result, sha256=files))
    print(json.dumps(result, indent=2))


def describe(trials, medians):
    """Report paired changes and their spread without a plotting dependency."""
    count = len(trials) // 2
    first = trials[0]
    mode = "Headless" if first.get("headless") else "15 Hz preview"
    print(f"{mode} | {count} pairs | {first['images']} images per run")
    print("Metric                   Live     Deferred    Paired change    Range")
    for key, name in (
        ("peak_mib", "Peak VRAM (MiB)"),
        ("total_s", "Total time (s)"),
        ("p95_ms", "Control P95 (ms)"),
    ):
        row = medians[key]
        changes = []
        for i in range(0, len(trials), 2):
            pair = {r["mode"]: r[key] for r in trials[i : i + 2]}
            changes.append(100 * (pair["reuse"] / pair["live"] - 1))
        print(
            f"{name:<19}{row['live']:10.2f}{row['reuse']:13.2f}"
            f"{row['paired_change_pct']:+14.2f}%    "
            f"{min(changes):+.2f}% to {max(changes):+.2f}%"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Check a published evidence folder without Isaac",
    )
    parser.add_argument(
        "--headless", action="store_true", help="Run a 20 s task without a viewport"
    )
    args = parser.parse_args()
    if args.verify:
        proof = read(args.out / "trials.json")
        require(analyze(proof["trials"]) == proof["medians"], "Medians differ")
        for name in ("timings.npz", "frames.csv"):
            require(
                digest(args.out / name) == proof["sha256"][name],
                "Digest differs for " + name,
            )
        with np.load(args.out / "timings.npz", allow_pickle=False) as readings:
            expected_keys = []
            motions = {}
            for row in proof["trials"]:
                prefix = f"pair{row['seed']}_{row['mode']}_"
                keys = ("control_ns", "device_ns", "device_mib")
                expected_keys.extend(prefix + k for k in keys)
                verify_timings(row, {k: readings[prefix + k] for k in keys})
                name = "motion_" + row["trace_sha256"]
                if name not in motions:
                    motions[name] = readings[name]
                verify_motion(row, motions[name])
            expected_keys.extend(motions)
            require(
                sorted(readings.files) == sorted(expected_keys),
                "Unexpected timing arrays",
            )
        with (args.out / "frames.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        expected = [
            (trial + 1, cam, i, (i + 1) * 12 - 1)
            for trial in range(len(proof["trials"]) // 2)
            for cam in VIEWS
            for i in range(proof["trials"][0]["controls"] // 12)
        ]
        got = [
            (int(r["trial"]), r["camera"], int(r["sample_id"]), int(r["control_id"]))
            for r in rows
        ]
        require(
            expected == got
            and all(
                0 <= float(r["mae_rgb_255"]) <= int(r["max_abs_rgb_255"]) <= 255
                for r in rows
            ),
            "Invalid image comparison",
        )
        print("Verified", len(rows), "matched frames")
        describe(proof["trials"], proof["medians"])
        return
    if not 1 <= args.pairs <= 20:
        parser.error("Choose 1 to 20 pairs")
    args.out.mkdir(parents=True, exist_ok=True)
    for i in range(args.pairs):
        pair = args.out / str(i + 1)
        pair.mkdir(exist_ok=True)
        for mode in MODES[:: 1 if i % 2 == 0 else -1]:
            folder = pair / mode
            if (folder / "summary.json").is_file():
                if (
                    read(folder / "summary.json").get("headless", False)
                    != args.headless
                ):
                    parser.error("Use a separate output directory for each protocol")
                continue
            print(i + 1, mode, flush=True)
            info = run(folder, mode, 1 + i, headless=args.headless)
            print(info["total_s"], info["peak_mib"], flush=True)
    summarize(args.out, args.pairs)


if __name__ == "__main__":
    main()
