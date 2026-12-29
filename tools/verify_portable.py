"""Recompute the portable dual-Panda results from compact, path-free measurements."""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from io import BytesIO, TextIOWrapper
import json
import math
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

import sim2hand
from sim2hand.adapters.isaac.bundle import PROFILE
from sim2hand.adapters.isaac.handover import DEMO_STEPS
from sim2hand.inspect import require
from sim2hand.render import quality
from sim2hand.storage import digest

if __package__:
    from .portable_chart import comparison, figure, timing_figure
    from .verify_results import verify_handover
else:
    from portable_chart import comparison, figure, timing_figure
    from verify_results import verify_handover

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs/results/portable"
MEASURED = ROOT / "docs/results/reuse/measurement-source.zip"
MEASURED_DIGEST = "b1e82f45d02489964c899778f4e6cd1d00630c25029f808fb9c8389d9d09cbb9"
MODES = ("live", "deferred")
VIEWS = ("high", "left", "right")
WIDTHS = (320, 1280)
STEPS = DEMO_STEPS
FRAMES = STEPS // 12
ORDER = [list(MODES), list(reversed(MODES)), list(MODES)]
THREE = (*MODES, "reuse")
ROTATIONS = [list(THREE[i:] + THREE[:i]) for i in range(len(THREE))]
PROTOCOLS = {
    "s2h.portable-study.v1": (("1.0.0",), MODES, ORDER, "s2h.portable-results.v1"),
    "s2h.portable-study.v2": (
        ("1.1.0", "1.2.0", "1.3.0", "1.3.1"),
        THREE,
        ROTATIONS,
        "s2h.portable-results.v2",
    ),
}


def files(modes=MODES):
    yield "protocol.json"
    for i in range(1, 4):
        folder = f"pair-{i:02d}/"
        for mode in modes[1:]:
            prefix = "" if modes == MODES else mode + "-"
            for name in ("comparison.json", "pixels.csv"):
                yield folder + prefix + name
        for mode in modes:
            for ext in ("npz", "csv", "json"):
                yield folder + mode + "." + ext


def rows(archive, name):
    with archive.open(name) as f:
        return list(csv.DictReader(TextIOWrapper(f, encoding="utf-8")))


def check_pipeline(record, mode):
    """Validate the per-process render receipts independently of the preset name."""
    workers = record["offline"]
    passes = {
        "live": [],
        "deferred": [[name] for name in VIEWS],
        "reuse": [list(VIEWS)],
    }[mode]
    require(
        [worker["cameras"] for worker in workers] == passes,
        "Unexpected worker count or camera order",
    )
    elapsed = record["total_s"] - record["capture_s"]
    for worker in workers:
        ticks = worker["tick"]
        count = len(worker["cameras"])
        require(
            worker["products"] == 1
            and type(worker["frames"]) is int
            and worker["frames"] >= count * FRAMES
            and len(ticks) == count
            and all(type(t) is int and t >= 0 for t in ticks)
            and len(set(ticks)) == 1
            and 0 < worker["render_s"] <= worker["duration_s"]
            and 0 < worker["device_peak_mib"] <= record["gpu"]["total_mib"],
            "Bad render product, tick or worker measurement",
        )
    require(
        math.isfinite(elapsed) and sum(w["duration_s"] for w in workers) < elapsed,
        "Worker durations exceed the post-capture interval",
    )
    sizes = {
        key: record[key]
        for key in ("bytes", "rgb_bytes", "cache_bytes", "released_cache_bytes")
    }
    require(
        all(type(n) is int and n >= 0 for n in sizes.values())
        and 0 < sizes["cache_bytes"] < sizes["rgb_bytes"] < sizes["bytes"]
        and (sizes["released_cache_bytes"] > 0) == (mode == "reuse"),
        "Inconsistent storage receipt",
    )
    return dict(offline_workers=len(workers), post_capture_s=elapsed, **sizes)


def timing(record, intervals):
    """Derive rates from the same clock for all arms, including process startup."""
    stats = record["writer"]
    require(
        stats["written"]
        == {"initial": 1, "commands": STEPS, "samples": FRAMES, "final": 1}
        and 0 < stats["peak_frames"] <= 128
        and 0 < stats["peak_bytes"] <= 8 * 1024**2
        and 0 <= stats["max_wait_s"] <= stats["blocked_s"] <= record["capture_s"]
        and 0 <= stats["flush_s"] <= record["capture_s"]
        and stats["batches"] > 0
        and stats["waits"] >= 0,
        "Writer bounds or state counts changed",
    )
    before = record["before_launch"]
    require(
        0 <= before["cpu_percent"] <= 100
        and 0 < before["available_ram_mib"] < math.inf,
        "Invalid starting CPU or host memory observation",
    )
    views = {}
    for worker in record["offline"]:
        require(
            len(worker["pass_s"]) == len(worker["cameras"])
            and all(0 < s < worker["duration_s"] for s in worker["pass_s"])
            and math.isclose(sum(worker["pass_s"]), worker["render_s"], abs_tol=1e-6),
            "Invalid camera pass times",
        )
        views.update(zip(worker["cameras"], worker["pass_s"]))
    return dict(
        p50_interval_ms=float(np.median(intervals)),
        p99_interval_ms=float(np.percentile(intervals, 99)),
        deadline_miss_fraction=float(np.mean(intervals > 1000 / 60 + 1)),
        capture_rtf=(STEPS / 60) / record["capture_s"],
        capture_physics_hz=2 * STEPS / record["capture_s"],
        end_to_end_rgb_hz=record["decoded"] / record["total_s"],
        blocked_s=stats["blocked_s"],
        offline_view_s=views,
        before_launch=before,
    )


def check_run(record, trace, intervals, telemetry, mode):
    expected = list(VIEWS) if mode == "live" else []
    require(
        record["setup"] == PROFILE
        and record["views"] == expected
        and record["training_products"] == len(expected)
        and record["registered_products"] >= len(expected)
        and record["controls"] == STEPS
        and record["physics_steps"] == 2 * STEPS
        and abs(record["sim_s"] - STEPS / 60) < 1e-5
        and record["samples"] == FRAMES
        and record["decoded"] == FRAMES * 3,
        "Wrong task or view count",
    )
    require(set(record["checks"]) == set(VIEWS), "Missing camera checks")
    tol = np.asarray(quality(PROFILE)["pose_tolerance"])
    for name, item in record["checks"].items():
        errors = np.array(item["max_errors"])
        require(
            item["camera"] == name
            and item["source_ids"] == item["decoded"] == FRAMES
            and item["physics_delta"] == 0
            and errors.shape == tol.shape
            and np.all((errors >= 0) & (errors <= tol)),
            "Bad replay check " + name,
        )
    verify_handover(trace, record["task"], STEPS, mode)
    require(
        intervals.shape == (STEPS - 1,)
        and np.all(intervals > 0)
        and np.isfinite(trace).all()
        and np.isfinite(intervals).all()
        and abs(np.percentile(intervals, 95) - record["p95_ms"]) < 1e-6,
        "Unexpected control interval data",
    )
    require(
        len(telemetry) == record["readings"] > 10
        and record["target_ms"] == 75
        and record["error"] is None,
        "Missing device readings",
    )
    times = np.asarray([int(r["offset_ns"]) for r in telemetry]) / 1e9
    memory = np.asarray([float(r["device_mib"]) for r in telemetry])
    available = np.asarray([float(r["free_mib"]) for r in telemetry])
    ram = np.asarray([float(r["system_ram_mib"]) for r in telemetry])
    gaps = np.diff(times) * 1000
    require(
        np.all(gaps > 0)
        and abs(max(gaps) - record["max_gap_ms"]) < 1e-5
        and sum(max(0, round(float(g) / record["target_ms"]) - 1) for g in gaps)
        == record["estimated_missed"]
        and 0 < record["capture_s"] < record["total_s"]
        and intervals.sum() / 1000 <= record["capture_s"]
        and abs(times[0]) < 1
        and abs(times[-1] - record["total_s"]) < 1
        and np.all((memory > 0) & (available >= 0))
        and np.all(np.isfinite(ram) & (ram > 0))
        and np.all(memory + available <= record["gpu"]["total_mib"] + 1e-6)
        and abs(max(memory) - record["device_peak_mib"]) < 1e-6,
        "Telemetry does not cover this run",
    )
    # The same continuous clock covers both phases, independent of the per-worker sampler.
    during = (times >= 0) & (times < record["capture_s"])
    require(during.sum() > 10, "Missing capture phase")
    return dict(
        other_products=record["registered_products"] - len(expected),
        capture_peak_mib=float(memory[during].max()),
        full_peak_mib=float(memory.max()),
        capture_s=record["capture_s"],
        total_s=record["total_s"],
        p95_interval_ms=record["p95_ms"],
        samples=record["readings"],
        max_gap_ms=record["max_gap_ms"],
        missed_estimate=record["estimated_missed"],
    )


def check_pixels(items, comparison, width=None):
    require(
        all(
            comparison[key] is True
            for key in ("full_trace_equal", "sample_columns_equal", "image_ids_equal")
        ),
        "Unmatched pair",
    )
    require(len(items) == len(VIEWS) * FRAMES, "Missing corresponding images")
    result = {}
    for i, name in enumerate(VIEWS):
        part = items[i * FRAMES : (i + 1) * FRAMES]
        values = []
        for j, row in enumerate(part):
            mae, rms, peak = (
                float(row[k])
                for k in ("mean_abs_rgb_255", "rmse_rgb_255", "max_abs_rgb_255")
            )
            require(
                row["camera"] == name
                and int(row["sample_id"]) == j
                and int(row["control_id"]) == 12 * (j + 1) - 1
                and 0 <= mae <= rms + 1e-5
                and rms <= peak + 1e-5
                and 0 <= peak <= 255
                and peak.is_integer(),
                f"Misaligned or invalid pixel statistics for {name} at {j}",
            )
            if width is not None:
                # The MAE was computed from integer RGB differences. A valid
                # mean must represent a whole sum at the declared resolution.
                total = mae * (width * (width * 3 // 4) * 3)
                require(
                    abs(total - round(total)) < 1e-5,
                    f"RGB mean incompatible with width {width} for {name} at {j}",
                )
            values.append(mae)
        result[name] = dict(
            mean=round(float(np.mean(values)), 9),
            p95=round(float(np.percentile(values, 95)), 9),
            worst=round(max(values), 9),
        )
        for key, value in result[name].items():
            require(
                abs(comparison["mae_rgb_255"][name][key] - value) < 1e-8,
                "Pixel summary mismatch",
            )
    return result


def paired_change(a, b):
    changes = [100 * (y - x) / x for x, y in zip(a, b)]
    return dict(median_pct=median(changes), range_pct=[min(changes), max(changes)])


def aggregate(pairs, modes=MODES):
    keys = [
        "capture_peak_mib",
        "full_peak_mib",
        "capture_s",
        "total_s",
        "p95_interval_ms",
    ]
    if modes == THREE:
        keys.extend(
            (
                "post_capture_s",
                "bytes",
                "rgb_bytes",
                "cache_bytes",
                "released_cache_bytes",
                "offline_workers",
            )
        )
    result = {}
    for key in keys:
        series = {m: [p[m][key] for p in pairs] for m in modes}
        result[key] = values = {m: median(seq) for m, seq in series.items()}
        if modes == MODES:
            # Retain byte-for-byte reproducibility of the published two-mode study.
            delta = paired_change(series["live"], series["deferred"])
            values.update(
                paired_change_pct=delta["median_pct"],
                paired_range_pct=delta["range_pct"],
            )
        elif key in ("offline_workers", "released_cache_bytes"):
            continue
        else:
            for base, candidate in (
                ("live", "deferred"),
                ("live", "reuse"),
                ("deferred", "reuse"),
            ):
                if key == "post_capture_s" and base == "live":
                    continue  # The live path has no offline worker.
                values[candidate + "_vs_" + base] = paired_change(
                    series[base], series[candidate]
                )
    return result


def cost_per_run(pairs, mode):
    """Only matched, completed trials. Average phases on the same denominator."""
    runs = [pair[mode] for pair in pairs]
    capture = mean(run["capture_s"] for run in runs)
    passes = mean(math.fsum(run["offline_view_s"].values()) for run in runs)
    total = mean(run["total_s"] for run in runs)
    other = total - capture - passes
    require(0 < capture < total and 0 <= passes and 0 < other, "Invalid time breakdown")
    return dict(capture=capture, passes=passes, other=other, total=total)


def matches_script(path, expected, *, historical=False):
    # Existing protocols hashed the bytes on the host that ran the study.
    # Accept either checkout convention, never arbitrary whitespace changes.
    if historical:
        require(digest(MEASURED) == MEASURED_DIGEST, "Measured source archive differs")
        with ZipFile(MEASURED) as z:
            normalized = z.read(path.relative_to(ROOT).as_posix())
    else:
        normalized = path.read_bytes().replace(b"\r\n", b"\n")
    return expected in (
        sha256(normalized).hexdigest(),
        sha256(normalized.replace(b"\n", b"\r\n")).hexdigest(),
    )


def recompute(archive, widths=WIDTHS):
    schema = json.loads(archive.read(f"{widths[0]}/protocol.json"))["schema"]
    require(schema in PROTOCOLS, "Unknown study schema")
    software, modes, orderings, result_schema = PROTOCOLS[schema]
    require(
        sorted(archive.namelist())
        == sorted(f"{w}/{p}" for w in widths for p in files(modes)),
        "Unexpected or missing study files",
    )
    result = dict(
        schema=result_schema,
        per_run=dict(
            controls=STEPS,
            physics_steps=STEPS * 2,
            seconds=STEPS / 60,
            samples=FRAMES,
            cameras=list(VIEWS),
            decoded=FRAMES * 3,
        ),
        sizes={},
    )
    environment = None
    for w in widths:
        protocol = json.loads(archive.read(f"{w}/protocol.json"))
        if modes == THREE:
            require(
                protocol["control_period_ms"] == 1000 / 60
                and protocol["deadline_tolerance_ms"] == 1
                and protocol["preview"] is False
                and (protocol["reserve_mib"], protocol["disk_mib"]) == (1500, 2048),
                "Unexpected control deadline, preview or device budget",
            )
        require(
            protocol["schema"] == schema
            and protocol["software"] in software
            and protocol["steps"] == STEPS
            and protocol["width"] == w
            and protocol["record_hz"] == 5
            and protocol["preset"] == "minimal"
            and protocol["order"] == orderings
            and protocol["quality"] == quality(PROFILE),
            "Unexpected study protocol",
        )
        for key, name in [
            ("script_sha256", "mixed.py"),
            ("adapter_sha256", "portable.py"),
        ]:
            require(
                matches_script(
                    ROOT / "examples" / "isaac" / name,
                    protocol[key],
                    historical=protocol["software"]
                    in ("1.0.0", "1.1.0", "1.2.0", "1.3.0"),
                ),
                "Host example changed: " + name,
            )
        pairs = []
        for i, order in enumerate(orderings, 1):
            base = f"{w}/pair-{i:02d}/"
            item = dict(order=order)
            traces = []
            for mode in modes:
                record = json.loads(archive.read(base + mode + ".json"))
                env = {k: record[k] for k in ("gpu", "version", "graphics")}
                if environment is None:
                    environment = env
                require(
                    environment == env,
                    "Different device, driver, renderer or Isaac build",
                )
                with np.load(
                    BytesIO(archive.read(base + mode + ".npz")), allow_pickle=False
                ) as data:
                    trace = data["trace"]
                    item[mode] = check_run(
                        record,
                        trace,
                        data["intervals_ms"],
                        rows(archive, base + mode + ".csv"),
                        mode,
                    )
                    if modes == THREE:
                        item[mode]["device_readings"] = item[mode].pop("samples")
                        require(
                            record["trial"] == i
                            and record["sequence"] == order.index(mode) + 1,
                            "Mismatched run order",
                        )
                        item[mode].update(check_pipeline(record, mode))
                        item[mode].update(timing(record, data["intervals_ms"]))
                    traces.append(trace)
            require(
                all(np.array_equal(traces[0], t) for t in traces[1:])
                and len({item[m]["other_products"] for m in modes}) == 1,
                "Commands, contacts, state or host products changed within a pair",
            )
            for mode in modes[1:]:
                prefix = "" if modes == MODES else mode + "-"
                item[prefix + "pixels"] = check_pixels(
                    rows(archive, base + prefix + "pixels.csv"),
                    json.loads(archive.read(base + prefix + "comparison.json")),
                    width=w if modes == THREE else None,
                )
            pairs.append(item)
        result["sizes"][str(w)] = dict(medians=aggregate(pairs, modes), pairs=pairs)
        if modes == THREE:
            result["sizes"][str(w)]["mean_seconds_per_run"] = {
                mode: cost_per_run(pairs, mode) for mode in modes
            }
            for key in (
                "p50_interval_ms",
                "p99_interval_ms",
                "deadline_miss_fraction",
                "capture_rtf",
                "capture_physics_hz",
                "end_to_end_rgb_hz",
                "blocked_s",
            ):
                result["sizes"][str(w)]["medians"][key] = {
                    mode: median(item[mode][key] for item in pairs) for mode in modes
                }
    result["environment"] = environment
    return result


def assemble(folders, dest, widths=WIDTHS):
    require(len(folders) == len(widths), "Supply one study for each resolution")
    require(
        not dest.exists() and not dest.is_symlink(),
        "Choose a fresh --results directory",
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".s2h-study-") as scratch:
        staging = Path(scratch) / "results"
        staging.mkdir()
        _write(folders, staging, widths)
        staging.rename(dest)


def figures(archive, summary):
    yield "timeline.svg", figure(archive, summary)
    if summary["schema"] == "s2h.portable-results.v2":
        yield "comparison.svg", comparison(summary)
        yield "comparison.zh-CN.svg", comparison(summary, True)
        yield "timing.svg", timing_figure(summary)
        yield "timing.zh-CN.svg", timing_figure(summary, True)


def _write(folders, dest, widths):
    path = dest / "measurements.zip"
    with ZipFile(path, "x") as archive:
        for width, folder in zip(widths, folders):
            require(
                not list(folder.rglob("failure.local.json"))
                and not list(folder.glob(".active-*")),
                "Incomplete or active study",
            )
            schema = json.loads((folder / "protocol.json").read_bytes())["schema"]
            require(schema in PROTOCOLS, "Unknown study schema")
            for rel in files(PROTOCOLS[schema][1]):
                src = folder / rel
                require(
                    src.resolve().is_relative_to(folder.resolve())
                    and src.stat().st_size < 4 * 1024**2,
                    f"Wrong input {rel}",
                )
                archive.writestr(
                    ZipInfo(f"{width}/{rel}"),
                    src.read_bytes(),
                    compress_type=ZIP_DEFLATED,
                )
    with ZipFile(path) as archive:
        summary = recompute(archive, widths)
        charts = dict(figures(archive, summary))
        for name, content in charts.items():
            (dest / name).write_bytes(content.encode("utf-8"))
    (dest / "summary.json").write_bytes(
        (
            json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        ).encode("utf-8")
    )
    (dest / "SHA256SUMS").write_bytes(
        "".join(
            f"{digest(dest / name)}  {name}\n"
            for name in ("measurements.zip", "summary.json", *charts)
        ).encode("ascii")
    )


def workload_hashes(root=ROOT, package=Path(sim2hand.__file__).resolve().parent):
    """Match the launch-time source snapshot, without trusting paths from a receipt."""
    modules = (
        "bench clock config doctor episode geometry inspect pressure render runtime "
        "session shard storage telemetry workflow"
    ).split()
    paths = {f"src/sim2hand/{name}.py": package / (name + ".py") for name in modules}
    for file in (package / "adapters/isaac").glob("*.py"):
        paths["src/sim2hand/adapters/isaac/" + file.name] = file
    for script in (
        "examples/isaac/mixed.py",
        "examples/isaac/portable.py",
        "tools/portable_study.py",
    ):
        paths[script] = root / script
    return {
        name: sha256(file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for name, file in sorted(paths.items())
    }


def check_source(dest, *, installed=False):
    receipt = json.loads((dest / "acceptance.json").read_bytes())
    recorded = receipt["source_sha256_lf"]
    if not installed:
        require(digest(MEASURED) == MEASURED_DIGEST, "Measured source archive differs")
        with ZipFile(MEASURED) as z:
            require(
                sorted(z.namelist()) == sorted(recorded), "Measured source list differs"
            )
            for name, expected in recorded.items():
                require(
                    sha256(z.read(name)).hexdigest() == expected,
                    "Measured source differs at " + name,
                )
        return len(recorded)
    current = workload_hashes()
    # The reader gained one legacy import branch after timing. Verify both
    # complete files. Receipt text is never executed or written into a package.
    if "reader_update" in receipt:
        update = receipt["reader_update"]
        name = "src/sim2hand/render.py"
        reader = Path(sim2hand.__file__).resolve().with_name("render.py")
        data = reader.read_bytes().replace(b"\r\n", b"\n")
        added = "\n".join(update["added_lines"]).encode("utf-8") + b"\n"
        require(
            current[name] == update["released_sha256_lf"]
            and added.strip()
            and data.count(added) == 1,
            "Released render.py or its recorded reader update differs",
        )
        measured = data.replace(added, b"", 1)
        require(
            sha256(measured).hexdigest() == recorded[name],
            "Measured render.py differs after removing the recorded reader update",
        )
        print(
            "Verified both versions of render.py (legacy online reader added after timing)"
        )
        current[name] = sha256(measured).hexdigest()
    diff = [
        k
        for k in sorted(recorded.keys() | current.keys())
        if recorded.get(k) != current.get(k)
    ]
    require(
        not diff,
        "Capture or rendering sources differ from the measured version: "
        + ", ".join(diff),
    )
    return len(recorded)


def verify(dest=RESULTS):
    sums = (dest / "SHA256SUMS").read_text(encoding="ascii").splitlines()

    def checksum(name):
        require(
            f"{digest(dest / name)}  {name}" in sums,
            "Checksum mismatch for " + name,
        )

    checksum("measurements.zip")
    checksum("summary.json")
    with ZipFile(dest / "measurements.zip") as archive:
        result = recompute(archive)
        for name, content in figures(archive, result):
            checksum(name)
            require(
                content.encode("utf-8") == (dest / name).read_bytes(),
                "Figure differs from device samples: " + name,
            )
    require(
        result == json.loads((dest / "summary.json").read_bytes()),
        "Published statistics differ",
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build", type=Path, nargs=2, metavar=("STUDY_320", "STUDY_1280")
    )
    parser.add_argument("--results", type=Path, default=RESULTS)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument(
        "--check-source",
        action="store_true",
        help="Verify the archived workload files against the hashes recorded at measurement time",
    )
    sources.add_argument(
        "--check-installed",
        action="store_true",
        help="Compare the installed package and local examples with the historical workload",
    )
    args = parser.parse_args()
    if (args.check_source or args.check_installed) and args.build:
        parser.error("Check sources against a published study, without --build")
    if args.build:
        assemble(args.build, args.results)
    if args.check_source or args.check_installed:
        kind = "installed" if args.check_installed else "archived"
        print(
            "Verified",
            check_source(args.results, installed=args.check_installed),
            kind,
            "workload files",
        )
    for width, data in verify(args.results)["sizes"].items():
        print(width, json.dumps(data["medians"], indent=2))
