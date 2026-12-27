"""Matched, headless comparison on one portable host. Requires local Isaac and Franka.

Only the current trial needs image storage. Public audit files contain numerical
data from this scripted task. No USD, model files, local paths or device IDs.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import csv
import json
import os
from pathlib import Path
import shutil
from tempfile import mkdtemp
import time

import h5py
import numpy as np

from sim2hand import __version__
from sim2hand.adapters.isaac.handover import evaluate, DEMO_STEPS
from sim2hand.adapters.isaac.bundle import PROFILE
from sim2hand.bench import directory_size, wait_for_idle, TARGET_MS, TOLERANCE_MS
from sim2hand.doctor import budget
from sim2hand.episode import metadata
from sim2hand.inspect import decode, require
from sim2hand.render import inspect_render, quality, render, version_path
from sim2hand.storage import digest, write_json
from sim2hand.telemetry import Monitor
from sim2hand.workflow import capture_host

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "examples/isaac/mixed.py"
VIEWS = ("high", "left", "right")
MODES = ("live", "deferred", "reuse")
STEPS = DEMO_STEPS


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_one(folder, mode, width, record):
    import psutil

    live = mode == "live"
    args = ["--steps", str(STEPS), "--width", str(width), "--audit"]
    if live:
        for view in VIEWS:
            args.extend(["--live", view])
    folder.mkdir()
    state, rgb = folder / "state", folder / "rgb"
    wait_for_idle()
    background = dict(
        cpu_percent=psutil.cpu_percent(interval=1),
        available_ram_mib=psutil.virtual_memory().available / 1024**2,
    )
    env = budget(
        folder,
        None,
        reserve_mib=1500,
        disk_mib=2048,
        allow_clients=os.getenv("S2H_IDLE_DESKTOP_CLIENTS", "").split(","),
    )
    device = env["gpu"][0]
    runtime = dict(timeout=3600, reserve=1500, disk=2048)
    preset = "reuse" if mode == "reuse" else "serial"
    clock = Monitor(folder / "device.csv", device["uuid"])
    with clock:
        t0 = time.perf_counter_ns()
        run = capture_host(SCRIPT, state, args=args, **runtime)
        t1 = time.perf_counter_ns()
        status = read(state / "mixed.json")
        require(
            status["views"] == (list(VIEWS) if live else []),
            "Unconfirmed camera configuration",
        )
        result = render(state, rgb, online=live, preset=preset, **runtime)
        t2 = time.perf_counter_ns()
    require(not clock.problem and clock.readings > 10, "Missing device telemetry")
    require(
        status["physics_steps"] == STEPS * 2
        and status["controls"] == STEPS
        and abs(status["sim_s"] - STEPS / 60) < 1e-5
        and status["samples"] == STEPS // 12,
        "Unexpected control, sampling or physics count",
    )
    meta = metadata(state)
    report = inspect_render(rgb)
    require(
        report["decoded"] == 3 * status["samples"]
        and report["cameras"] == list(VIEWS)
        and not report["missing_ticks"]
        and not report["missed"],
        "Incomplete RGB result",
    )
    workers = [v["worker"] for v in result["stages"] if "worker" in v]
    require(
        [v["live"] for v in result["stages"] if "live" in v] == status["views"]
        and len(workers) == {"live": 0, "deferred": 3, "reuse": 1}[mode],
        "A training view was skipped or unexpectedly rerendered",
    )
    offline = []
    for worker in workers:
        output = worker["result"]
        passes = output["passes"]
        products = output["training_products"]
        require(
            len(products) == 1
            and all(p["training_products"] == products for p in passes)
            and set(output["product_events"]) == set(products)
            and output["product_events"][products[0]]
            >= len(passes) * status["samples"],
            "Unexpected rendering activity",
        )
        offline.append(
            dict(
                cameras=[p["camera_ids"][0] for p in passes],
                products=len(products),
                frames=output["product_events"][products[0]],
                tick=[p["tick"] for p in passes],
                pass_s=[p["render_s"] for p in passes],
                render_s=output["render_s"],
                duration_s=worker["duration_s"],
                device_peak_mib=worker["device_peak_mib"],
            )
        )
    require(
        [c for w in offline for c in w["cameras"]] == ([] if live else list(VIEWS)),
        "Wrong offline camera order",
    )
    with np.load(state / "trace.npz", allow_pickle=False) as f:
        task = evaluate(f["trace"])
        require(
            task["success"] and len(f["begins"]) == STEPS,
            "Incomplete handover or interval trace",
        )
        intervals = np.diff(f["begins"]) / 1e6
        np.savez_compressed(
            record / f"{mode}.npz", trace=f["trace"], intervals_ms=intervals
        )
    with (
        (folder / "device.csv").open(encoding="utf-8") as src,
        (record / f"{mode}.csv").open("w", newline="", encoding="utf-8") as dst,
    ):
        writer = csv.writer(dst)
        writer.writerow(["offset_ns", "device_mib", "free_mib", "system_ram_mib"])
        for x in csv.DictReader(src):
            writer.writerow(
                [
                    int(x["monotonic_ns"]) - t0,
                    x["device_mib"],
                    x["free_mib"],
                    x["system_ram_mib"],
                ]
            )
    return dict(
        **status,
        setup=meta["scene"]["profile"],
        task=task,
        trajectory=meta["trajectory_sha256"],
        version=env["isaac_version"],
        gpu={k: device[k] for k in ("name", "driver", "total_mib")},
        graphics=run["graphics"],
        capture_s=(t1 - t0) / 1e9,
        total_s=(t2 - t0) / 1e9,
        p95_ms=float(np.percentile(intervals, 95)),
        capture_device_peak_mib=run["device_peak_mib"],
        before_launch=background,
        writer=meta["writer"],
        bytes=directory_size(folder),
        rgb_bytes=directory_size(rgb),
        cache_bytes=directory_size(rgb / "cache"),
        released_cache_bytes=result.get("released_cache_bytes", 0),
        offline=offline,
        decoded=report["decoded"],
        checks=report["checks"],
        manifest_id=report["render_id"],
        **clock.summary(),
    )


def compare(folder, record, second="deferred"):
    """Independently decode corresponding frames, with an exact task and source-ID gate."""
    modes = ("live", second)
    with ExitStack() as stack:
        traces = [
            stack.enter_context(np.load(record / f"{m}.npz", allow_pickle=False))[
                "trace"
            ]
            for m in modes
        ]
        require(
            np.array_equal(*traces), "Full-rate commands, poses or contacts changed"
        )
        versions = [version_path(folder / m / "rgb") for m in modes]
        plans = [read(root / "index.json")["recipe"] for root in versions]
        for name in ("cameras", "quality", "graphics", "isaac"):
            require(plans[0][name] == plans[1][name], "Mismatched " + name)
        streams = [
            stack.enter_context(h5py.File(v / "images.hdf5", "r")) for v in versions
        ]
        states = [
            stack.enter_context(h5py.File(v / "episode" / "trajectory.hdf5", "r"))
            for v in versions
        ]
        for group, columns in {
            "commands": (
                "action",
                "pre_q",
                "post_q",
                "control_id",
                "physics_step",
                "tick",
                "source",
                "time",
            ),
            "samples": (
                "q",
                "mounts",
                "objects",
                "root",
                "other_roots",
                "sample_id",
                "tick",
                "physics_step",
                "source",
                "control_id",
            ),
        }.items():
            for key in columns:
                require(
                    np.array_equal(*(s[group][key][:] for s in states)),
                    "Mismatch " + group + "/" + key,
                )
        diff = {}
        out = stack.enter_context(
            (record / f"{second}-pixels.csv").open("w", encoding="utf-8", newline="")
        )
        writer = csv.writer(out)
        writer.writerow(
            [
                "camera",
                "sample_id",
                "control_id",
                "mean_abs_rgb_255",
                "rmse_rgb_255",
                "max_abs_rgb_255",
            ]
        )
        for spec in plans[0]["cameras"]:
            cam = spec["id"]
            values = []
            for key in ("sample_id", "control_id", "segment"):
                require(
                    np.array_equal(
                        *(f["streams/" + cam + "/" + key][:] for f in streams)
                    ),
                    cam + " " + key,
                )
            for j in range(STEPS // 12):
                pair = [
                    decode(
                        f["observations/images/" + cam][j], tuple(spec["resolution"])
                    )
                    for f in streams
                ]
                d = np.abs(pair[0].astype(np.int16) - pair[1])
                mae = float(d.mean())
                writer.writerow(
                    [
                        cam,
                        j,
                        states[0]["samples/control_id"][j],
                        mae,
                        float(np.sqrt(np.mean(np.square(d, dtype=np.float32)))),
                        int(d.max()),
                    ]
                )
                values.append(mae)
            diff[cam] = dict(
                mean=float(np.mean(values)),
                p95=float(np.percentile(values, 95)),
                worst=float(max(values)),
            )
    return dict(
        full_trace_equal=True,
        sample_columns_equal=True,
        image_ids_equal=True,
        mae_rgb_255=diff,
    )


@contextmanager
def scratch(out):
    """Wait for Windows to release the last Kit worker's log directory."""
    path = Path(mkdtemp(dir=out, prefix=".active-"))
    try:
        yield path
    finally:
        for delay in (0.2, 0.5, 1, 2, 4, 8, 16, None):
            try:
                shutil.rmtree(path)
                break
            except PermissionError:
                if delay is None:
                    raise
                time.sleep(delay)


def study(out, width, repeat, resume=False):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=resume)
    protocol = dict(
        schema="s2h.portable-study.v2",
        software=__version__,
        steps=STEPS,
        width=width,
        order=[list(MODES[i:] + MODES[:i]) for i in range(repeat)],
        quality=quality(PROFILE),
        preset="minimal",
        record_hz=5,
        control_period_ms=TARGET_MS,
        deadline_tolerance_ms=TOLERANCE_MS,
        preview=False,
        reserve_mib=1500,
        disk_mib=2048,
        scope="Fresh captures, rotating mode order and shared shader caches. Whole-device measurements.",
        script_sha256=digest(SCRIPT),
        adapter_sha256=digest(SCRIPT.with_name("portable.py")),
    )
    if resume:
        require(
            read(out / "protocol.json") == json.loads(json.dumps(protocol)),
            "Protocol changed. Start in a new output directory.",
        )
        require(
            not any(out.glob(".active-*")),
            "A pair is still active or awaiting cleanup.",
        )
    else:
        write_json(out / "protocol.json", protocol)
    for i, order in enumerate(protocol["order"], 1):
        dest = out / f"pair-{i:02d}"
        if resume and dest.exists():
            require(
                all(
                    (dest / f"{m}-pixels.csv").is_file()
                    and all(
                        read(dest / f"{m}-comparison.json")[k]
                        for k in (
                            "full_trace_equal",
                            "sample_columns_equal",
                            "image_ids_equal",
                        )
                    )
                    for m in MODES[1:]
                )
                and all(
                    (dest / f"{m}.{ext}").is_file()
                    for m in MODES
                    for ext in ("json", "csv", "npz")
                )
                and not (dest / "failure.local.json").exists(),
                "Incomplete pair. Preserve this attempt and start in a new output directory.",
            )
            continue
        dest.mkdir()
        with scratch(out) as folder:
            try:
                results = {}
                for sequence, mode in enumerate(order, 1):
                    print(i, mode, width, flush=True)
                    results[mode] = result = run_one(folder / mode, mode, width, dest)
                    result["trial"] = i
                    result["sequence"] = sequence
                    write_json(dest / f"{mode}.json", result)
                    print(
                        mode,
                        round(result["device_peak_mib"], 2),
                        "MiB",
                        round(result["total_s"], 2),
                        "s",
                        flush=True,
                    )
                a = results["live"]
                for mode in MODES[1:]:
                    b = results[mode]
                    require(
                        all(
                            a[k] == b[k]
                            for k in (
                                "gpu",
                                "version",
                                "graphics",
                                "sim_s",
                                "physics_steps",
                                "controls",
                                "samples",
                            )
                        ),
                        "Paired configuration changed",
                    )
                    require(
                        (a["training_products"], b["training_products"]) == (3, 0),
                        "Unexpected training product count",
                    )
                    checks = compare(folder, dest, mode)
                    write_json(dest / f"{mode}-comparison.json", checks)
                print(
                    "Matched controls, contacts, physical ticks, camera IDs and RGB counts",
                    flush=True,
                )
            except BaseException as exc:
                # Keep only the small failure record and worker log tails from this attempt.
                write_json(
                    dest / "failure.local.json",
                    dict(
                        error=str(exc),
                        tails=[
                            p.read_bytes()[-8000:].decode("utf-8", "replace")
                            for p in folder.rglob("kit.log")
                        ],
                    ),
                )
                raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--width", choices=(320, 1280), default=320, type=int)
    parser.add_argument("--repeat", choices=(1, 3), default=1, type=int)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue between completed pairs with the same protocol",
    )
    study(**vars(parser.parse_args()))
