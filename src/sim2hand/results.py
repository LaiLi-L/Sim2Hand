"""Offline reduction of paired measurements. No simulator imports or synthetic samples."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from statistics import median

import numpy as np

from .bench import read
from .evidence import verify_pair
from .inspect import require
from .storage import write_json

GROUPS = ("A", "B", "C", "D", "E", "F", "C-E")
METRICS = (
    "wall_s",
    "device_peak_mib",
    "system_ram_peak_mib",
    "disk_bytes",
    "capture_s",
    "capture_rtf",
    "steps_per_s",
    "p50_ms",
    "p95_ms",
    "p99_ms",
    "deadline_miss_fraction",
    "preview_calls_per_wall_s",
    "viewport_events",
    "training_events",
    "images_per_wall_s",
    "sets_per_wall_s",
    "record_hook_plus_encode_s",
    "writer_blocked_s",
    "max_gap_ms",
    "background_mib",
    "median_gap_ms",
    "estimated_missed",
    "merge_s",
    "handoff_s",
)
PARTS = (
    "capture_setup",
    "capture",
    "capture_exit",
    "handoff",
    "render_setup",
    "render",
    "render_exit",
    "merge",
    "other",
)


def csv_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def stats(values):
    nums = [float(v) for v in values if v is not None and math.isfinite(v)]
    return (
        dict(n=len(nums), median=median(nums), min=min(nums), max=max(nums))
        if nums
        else None
    )


def aggregate(rows):
    result = {}
    for g in GROUPS:
        items = [x for x in rows if x["group"] == g]
        valid = [x for x in items if x["qualified"]]
        all_timed = all(x.get("wall_s") is not None for x in items)
        result[g] = dict(
            attempts=len(items),
            eligible=len(valid),
            seconds_per_eligible=sum(x["wall_s"] for x in items) / len(valid)
            if valid and all_timed
            else None,
            metrics={k: stats(x.get(k) for x in valid) for k in METRICS},
        )
    return result


def observe(path, attempt, uuid):
    """Recompute the peak, verify device identity and preserve spikes when downsampling."""
    t = []
    y = []
    ram = []
    for row in csv_rows(path):
        require(row["gpu_uuid"] == uuid, "Mixed GPUs in telemetry")
        t.append((int(row["monotonic_ns"]) - attempt["start_ns"]) / 1e9)
        y.append(float(row["device_mib"]))
        if row["system_ram_mib"]:
            ram.append(float(row["system_ram_mib"]))
    require(
        len(t) >= 2 and len(t) == attempt["readings"] and not attempt.get("error"),
        "Missing GPU observations",
    )
    require(all(math.isfinite(v) and v >= 0 for v in y + ram), "Invalid memory sample")
    require(
        t[0] >= -0.5 and t[-1] <= attempt["wall_s"] + 0.5 and min(np.diff(t)) > 0,
        "Invalid telemetry boundaries",
    )
    require(
        abs(max(y) - attempt["device_peak_mib"]) < 1e-6,
        "Telemetry and declared peak disagree",
    )
    bins = min(650, len(t))
    points = []
    for i in range(bins):
        a = i * len(t) // bins
        b = (i + 1) * len(t) // bins
        k = max(range(a, b), key=y.__getitem__)
        points.append((t[k], y[k]))
    return dict(
        background_mib=y[0],
        system_ram_peak_mib=max(ram, default=None),
        median_gap_ms=median(np.diff(t)) * 1000,
    ), points


def breakdown(attempt):
    parts = dict.fromkeys(PARTS, 0.0)
    mode = "capture" if attempt["group"] in "ABCD" else "render"
    for worker in attempt["workers"]:
        phase = next(p for p in worker["phases"] if p["stage"] == mode)
        parts[mode + "_setup"] += phase["offset_s"]
        parts[mode] += phase["wall_s"]
        parts[mode + "_exit"] += max(
            0, worker["duration_s"] - phase["offset_s"] - phase["wall_s"]
        )
    parts["merge"] = attempt.get("merge_s", 0)
    parts["other"] = attempt["wall_s"] - sum(parts.values())
    require(parts["other"] >= -0.005, "Phase durations exceed wall time")
    parts["other"] = max(0, parts["other"])
    return parts


def continuous(chain, c, e):
    """A restart between capture and reconstruction cannot supply a continuous trace."""
    require(
        c["status"] == e["status"] == chain["status"] == "complete", "Incomplete chain"
    )
    require(
        chain["start_ns"] <= c["start_ns"] < e["start_ns"]
        and chain["start_ns"] + chain["wall_s"] * 1e9
        >= e["start_ns"] + e["wall_s"] * 1e9 - 1000,
        "Chain does not enclose these attempts",
    )
    gap = chain["wall_s"] - c["wall_s"] - e["wall_s"]
    require(gap >= -0.005, "Unexpected overlap of C and E")
    parts = {k: c["parts_s"][k] + e["parts_s"][k] for k in PARTS}
    parts["handoff"] = max(gap, 0)
    return dict(
        chain,
        group="C-E",
        parts_s=parts,
        handoff_s=gap,
        merge_s=e["merge_s"],
        disk_bytes=c["disk_bytes"] + e["disk_bytes"],
        decoded=e["decoded"],
        images_per_wall_s=e["decoded"] / chain["wall_s"],
        sets_per_wall_s=e["decoded"] / 3 / chain["wall_s"],
        capture_total_s=c["wall_s"],
        offline_total_s=e["wall_s"],
    )


def intervals(path):
    starts = np.array([int(r["begin_ns"]) for r in csv_rows(path)], dtype=np.int64)
    periods = np.diff(starts) * 1e-6
    require(len(periods) and periods.min() > 0, "Control time goes backwards")
    return periods


def summarise_attempt(path, attempt, index, matched, protocol, curves, periods):
    key = attempt["group"]
    chain = key == "C-E"
    row = dict(pair=index, qualified=False, **attempt)
    if attempt["status"] != "complete":
        return row
    extra, points = observe(
        path / ("C-E-telemetry.csv" if chain else "telemetry.csv"),
        attempt,
        protocol["machine"]["gpu_uuid"],
    )
    curves[index, key] = points
    row.update(**extra, qualified=matched)
    if chain:
        return row
    row["parts_s"] = breakdown(row)
    if key in "ABCD":
        rel = Path(attempt["workers"][0]["jobdir"])
        require(
            rel.parts[:2] == ("state", "logs")
            and len(rel.parts) == 3
            and ".." not in rel.parts,
            "Unexpected worker path",
        )
        samples = intervals(path / rel / "controls.csv")
        require(
            len(samples) == protocol["steps"] - 1
            and attempt["physical_steps"] == protocol["steps"] * 2,
            "Step count mismatch",
        )
        require(
            attempt["samples"] == protocol["steps"] // 12
            and not attempt["missed"]
            and not attempt["missing_ticks"],
            "Missing samples",
        )
        require(
            np.allclose(
                np.percentile(samples, [50, 95, 99]),
                [row[f"p{n}_ms"] for n in (50, 95, 99)],
            ),
            "Control statistics mismatch",
        )
        require(
            abs(
                np.mean(samples > protocol["deadline_ms"] + protocol["tolerance_ms"])
                - row["deadline_miss_fraction"]
            )
            < 1e-8,
            "Deadline mismatch",
        )
        require(
            attempt["training_products"] == (3 if key in "AB" else 0),
            "Wrong live cameras",
        )
        require(
            key != "D" or row["viewport_calls"] == row["viewport_events"] == 0,
            "Unexpected headless preview",
        )
        require(
            attempt["writer"]["written"]["commands"] == protocol["steps"],
            "Missing recorded commands",
        )
        row["writer_blocked_s"] = row["writer"]["blocked_s"]
        periods[index, key] = samples
    return row


def reduction(rows, first, second, field):
    # Use per-pair ratios. Never compare different trials or mix in failed runs.
    lookup = {(r["pair"], r["group"]): r.get(field) for r in rows if r["qualified"]}
    return stats(
        100 * (1 - v / lookup[i, first])
        for (i, k), v in lookup.items()
        if k == second and v is not None and lookup.get((i, first))
    )


def write_flat(rows, path):
    columns = [
        "pair",
        "group",
        "status",
        "qualified",
        "seed",
        "samples",
        "decoded",
        "missed",
        "missing_ticks",
        "physical_steps",
        "training_products",
        "viewport_calls",
        "readings",
        *METRICS,
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=columns + list(PARTS), extrasaction="ignore"
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, **row.get("parts_s", {})})


def partial_attempts(pair, index, seed):
    """Expose both components and their interrupted chain without mixing retries."""
    for folder in sorted(pair.glob("partial-chain-*")):
        require(
            folder.resolve() == folder and (folder / "C-E-telemetry.csv").is_file(),
            "Missing partial chain trace",
        )
        history = dict(pair=index, qualified=False, prior_chain=folder.name)
        for group in "CEF":
            path = folder / group / "attempt.json"
            if not path.exists():
                continue
            attempt = read(path)
            require(
                attempt["group"] == group and attempt["seed"] == seed,
                "Previous trial has a different seed or group",
            )
            if attempt["status"] == "complete":
                attempt["status"] = "unpaired"
            yield dict(attempt, **history)
        # No reliable end time survived. The telemetry is a lower bound only.
        yield dict(group="C-E", seed=seed, status="incomplete", **history)


def summarize(root):
    """Re-verify data on every call. Results include all attempts and paired estimates."""
    root = Path(root).resolve()
    protocol = read(root / "protocol.json")
    require(
        protocol["schema"] == "s2h.benchmark.v1" and protocol["backend"] == "isaac",
        "Not an Isaac A–F suite",
    )
    curves = {}
    periods = {}
    rows = []
    evidence = []
    issues = []
    for i in range(1, protocol["repeat"] + 1):
        pair = root / f"pair-{i:02d}"
        rows.extend(partial_attempts(pair, i, protocol["seeds"][i - 1]))
        for old in sorted(pair.glob("*-incomplete-*/attempt.json")):
            rows.append(dict(read(old), pair=i, qualified=False))
        runs = {
            k: read(pair / k / "attempt.json")
            for k in "ABCDEF"
            if (pair / k / "attempt.json").is_file()
        }
        matched = False
        if len(runs) == 6 and all(r["status"] == "complete" for r in runs.values()):
            try:
                for k, r in runs.items():
                    require(
                        (r["group"], r["seed"]) == (k, protocol["seeds"][i - 1]),
                        "Attempt metadata mismatch",
                    )
                quality = verify_pair(pair, protocol)
                matched = quality["matched"]
                evidence.append(dict(pair=i, **quality))
                if not matched:
                    issues.append(f"#{i} 轨迹或事件不一致")
            except (ValueError, KeyError, RuntimeError, OSError, IndexError) as exc:
                issues.append(f"#{i} quality / {type(exc).__name__}: {exc}")
        else:
            issues.append(f"#{i} 实验不完整")
        current = {}
        for group, attempt in runs.items():
            try:
                current[group] = summarise_attempt(
                    pair / group, attempt, i, matched, protocol, curves, periods
                )
            except (
                ValueError,
                KeyError,
                RuntimeError,
                OSError,
                IndexError,
                StopIteration,
            ) as exc:
                current[group] = dict(attempt, pair=i, qualified=False)
                issues.append(f"#{i} {group} / {type(exc).__name__}: {exc}")
                matched = False
        if not matched:
            for row in current.values():
                row["qualified"] = False
        rows.extend(current.values())
        c, e = current.get("C", {}), current.get("E", {})
        if c.get("parts_s") and e.get("parts_s") and (pair / "C-E.json").exists():
            try:
                chain = continuous(read(pair / "C-E.json"), c, e)
                rows.append(
                    summarise_attempt(
                        pair, chain, i, matched, protocol, curves, periods
                    )
                )
            except (ValueError, KeyError, RuntimeError, OSError, IndexError) as exc:
                issues.append(f"#{i} C→E / {type(exc).__name__}: {exc}")
        else:
            issues.append(f"#{i} C→E 缺少连续观测")
    counts = aggregate(rows)
    # A previous failed attempt, or a chain resumed mid-run, requires independent bookkeeping.
    if any(
        not r["qualified"] and r["group"] in ("C", "E") and "prior_chain" not in r
        for r in rows
    ):
        counts["C-E"]["seconds_per_eligible"] = None
        issues.append("C 或 E 曾有未配对尝试，连续链每条合格成本不可用")
    comparable = protocol["steps"] == 3600 and counts["C-E"]["eligible"] >= 3
    changes = (
        {
            a + "→" + b: {
                metric: reduction(rows, a, b, metric)
                for metric in ("device_peak_mib", "wall_s")
            }
            for a, b in (
                ("A", "B"),
                ("B", "C"),
                ("C", "D"),
                ("F", "E"),
                ("A", "C-E"),
                ("B", "C-E"),
            )
        }
        if comparable
        else {}
    )
    result = dict(
        schema="s2h.results.v1",
        protocol=protocol,
        comparable=comparable,
        attempts=rows,
        aggregates=counts,
        paired_reduction_percent=changes,
        evidence=evidence,
        issues=issues,
    )
    write_json(root / "summary.json", result)
    write_flat(rows, root / "attempts.csv")
    from .charts import report

    report(root, result, curves, periods)
    return result
