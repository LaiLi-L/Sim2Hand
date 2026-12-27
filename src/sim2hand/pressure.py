"""Separate measured backpressure, sampled device growth and a throughput estimate."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from statistics import median

import h5py

from .inspect import require


def trend(values):
    """Reject a single cache step as evidence of sustained growth.

    Compare four consecutive medians. The rule is an observable heuristic, not
    allocator attribution. It intentionally has a blind spot for slow growth.
    """
    n = len(values)
    require(all(math.isfinite(v) and v >= 0 for v in values), "Invalid memory sample")
    if n < 16:
        return dict(status="short", samples=n)
    windows = [median(values[i * n // 4 : (i + 1) * n // 4]) for i in range(4)]
    delta = windows[-1] - windows[0]
    threshold = max(64.0, 0.03 * windows[0])
    growing = delta >= threshold and all(
        b - a >= threshold / 10 for a, b in zip(windows, windows[1:])
    )
    return dict(
        status="rising" if growing else "no_signal",
        samples=n,
        medians_mib=windows,
        delta_mib=delta,
        threshold_mib=threshold,
    )


def window(readings, target_hz):
    """One read and one synchronous write of *all* views per observation."""
    require(
        readings and type(target_hz) in (float, int) and 0 < target_hz <= 1000,
        "Invalid pressure window or target rate",
    )
    period = 1000 / target_hz
    products = [r["products"] for r in readings]
    require(
        all(type(value) is int and value >= 0 for value in products),
        "Invalid product count",
    )
    device = trend([r["device_mib"] for r in readings])
    times = {}
    for key in ("read_ms", "write_ms", "encode_ms", "io_ms"):
        values = sorted(r[key] for r in readings)
        require(
            all(math.isfinite(v) and v >= 0 for v in values), "Invalid probe duration"
        )
        times[key] = dict(
            mean=sum(values) / len(values),
            p50=median(values),
            p95=values[math.ceil(len(values) * 0.95) - 1],
        )
    codes = []
    if max(products) > products[0]:
        codes.append("products")
    if device["status"] == "rising":
        codes.append("growth")
    if times["write_ms"]["mean"] > period:
        codes.append(
            "encoding"
            if times["encode_ms"]["mean"] >= times["io_ms"]["mean"]
            else "disk"
        )
    if times["read_ms"]["mean"] + times["write_ms"]["mean"] > period:
        codes.append("cadence")
    return dict(
        samples=len(readings),
        target_hz=target_hz,
        period_ms=period,
        times=times,
        device=device,
        product_range=[min(products), max(products)],
        codes=codes,
        scope="frozen synchronous camera groups, device total, buffered file writes",
    )


def writer_summary(meta):
    stats = meta["writer"]
    limits = meta["plan"]["requested"]
    report = {
        k: stats.get(k)
        for k in (
            "peak_frames",
            "peak_bytes",
            "waits",
            "max_wait_s",
            "blocked_s",
            "flush_s",
        )
    }
    report.update(frame_limit=limits["queue_frames"], byte_limit=limits["queue_bytes"])
    if stats.get("waits") is None:
        report["status"] = "legacy"
    elif stats["waits"]:
        report["status"] = "waited"
    else:
        report["status"] = "no_wait"
    return report


def capture_trend(source):
    """Use only the recorded control interval and the same launch's local clock."""
    src = Path(source).resolve()
    receipt = src / "capture.json"
    if not receipt.is_file() or receipt.resolve().parent != src:
        return dict(status="unavailable")
    try:
        run = json.loads(receipt.read_text(encoding="utf-8"))
        # Do not follow a path from the recording to a different user's directory.
        folder = (src / "logs" / Path(run["jobdir"]).name).resolve()
        trace = folder / "telemetry.csv"
        info = folder / "run.json"
        if (
            not folder.is_relative_to(src)
            or not trace.resolve().is_relative_to(folder)
            or not info.resolve().is_relative_to(folder)
            or not trace.is_file()
            or not info.is_file()
            or json.loads(info.read_text(encoding="utf-8"))["start_ns"]
            != run["start_ns"]
        ):
            return dict(status="unavailable")
        with h5py.File(src / "trajectory.hdf5", "r") as f:
            start, end = int(f["commands/submit_ns"][0]), int(f["commands/end_ns"][-1])
        if (
            not run["start_ns"]
            <= start
            < end
            <= run["start_ns"] + int(run["duration_s"] * 1e9)
        ):
            return dict(status="unavailable")
        # Coalesce to at most 4096 time bins even for very long runs.
        width = max(1, (end - start) // 4096 + 1)
        values = {}
        with trace.open(encoding="utf-8") as file:
            for row in csv.DictReader(file):
                stamp = int(row["monotonic_ns"])
                if start <= stamp <= end:
                    slot = (stamp - start) // width
                    values[slot] = float(row["device_mib"])
        return dict(
            **trend([values[k] for k in sorted(values)]), span_s=(end - start) / 1e9
        )
    except (OSError, KeyError, ValueError, TypeError, IndexError, csv.Error):
        return dict(status="unavailable")
