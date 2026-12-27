"""Recompute the public A and B vs C→E evidence from raw CSV and command arrays on CPU."""

from pathlib import Path
from hashlib import sha256
import csv
from io import BytesIO, TextIOWrapper
import json
from statistics import median
from zipfile import ZipFile
import argparse

import numpy as np
import h5py
from functools import lru_cache

from sim2hand.adapters.isaac import handover
from sim2hand.adapters.isaac.desk import VERSION as DESK, training_views
from sim2hand.evidence import panda_differences

from sim2hand.inspect import require
from sim2hand.storage import digest


@lru_cache(maxsize=3)
def _targets(steps):
    return np.stack([handover.scripted(i) for i in range(steps)])


def verify_handover(trace, record, steps, label):
    """Reconstruct every grasp, airborne overlap and released placement."""
    require(
        trace.shape == (steps, 70)
        and np.allclose(trace[:, :18], _targets(steps), rtol=0, atol=1e-12),
        label + " unexpected Panda commands",
    )
    computed = handover.evaluate(trace)
    require(
        computed["success"]
        and record["success"]
        and computed["contacts"] == record["contacts"]
        and len(computed["transfers"])
        == len(record["transfers"])
        == steps // handover.PER_PASS,
        label + " incomplete handover",
    )
    for real, published in zip(computed["transfers"], record["transfers"], strict=True):
        for k, v in real.items():
            if type(v) is float:
                require(abs(v - published[k]) < 1e-12, label + k)
            else:
                require(v == published[k], label + k)


def verify_loader(path, meta, render_id):
    data = json.loads(path.read_text(encoding="utf-8"))
    source, proof = data["source"], data["proof"]
    n = meta["samples"] - 1
    require(
        source["contract"] == handover.PROFILE
        and source["sha256"] == meta["trajectory_sha256"]
        and source["render_id"] == render_id
        and source["units"] == handover.UNITS
        and source["state_names"] == source["action_names"] == meta["scene"]["joints"]
        and source["resolutions"]
        == {s["id"]: s["resolution"] for s in meta["scene"]["cameras"]}
        and source["command_ids"] == list(range(12, 1200, 12))
        and source["source_rows"] == list(range(n))
        and source["omitted_terminal"] == 1
        and proof["frames"] == len(proof["checked"]) == n
        and proof["fps"] == 5
        and source["horizon"] == 16
        and proof["loader"] == "lerobot==" + source["versions"]["lerobot"],
        "Loader proof does not match this recording",
    )
    for k, row in enumerate(proof["checked"]):
        require(
            row["row"] == k
            and row["valid"] == min(16, n - k)
            and row["mask"] == [k + i >= n for i in range(16)]
            and row["rgb_matches"] == 3
            and 0 <= row["time_error_s"] < 1e-4,
            f"Loader window mismatch at {k}",
        )


def verify_panda_sample(root, asset):
    with ZipFile(root / "panda-sample.zip") as z:
        meta = json.loads(z.read("panda/manifest.json"))
        summary = json.loads(z.read("panda/capture.json"))
        if (root / "loader.json").is_file():
            render_id = json.loads(z.read("rgb/render.json"))["render_id"]
            verify_loader(root / "loader.json", meta, render_id)
        logs = "panda/" + summary["jobdir"] + "/"
        trace = np.load(BytesIO(z.read(logs + "trace.npy")), allow_pickle=False)
        require(
            meta["scene"]["profile"] == handover.PROFILE
            and meta["scene"]["asset"] == asset
            and meta["samples"] == 100
            and not summary["result"]["training_products"],
            "Different Panda scene or preview",
        )
        verify_handover(trace, summary["result"], handover.DEMO_STEPS, "Panda showcase")
        verify_trace_rows(trace, z.read("panda/trajectory.hdf5"))


def verify_trace_rows(trace, trajectory):
    """Match every control, contact substep and captured state to its raw trace."""
    with h5py.File(BytesIO(trajectory), "r") as f:
        c, s = f["commands"], f["samples"]
        ids = s["control_id"][:]
        require(
            np.array_equal(ids, np.arange(11, len(trace), 12))
            and np.array_equal(c["action"][:], trace[:, :18])
            and np.array_equal(c["post_q"][:], trace[:, 18:36])
            and np.array_equal(c["events"][:], trace[:, 50:])
            and np.array_equal(s["q"][:], trace[ids, 18:36])
            and np.array_equal(s["objects"][:].reshape(len(ids), 14), trace[ids, 36:50])
            and np.array_equal(s["events"][:], trace[ids, 50:]),
            "Sample states or 120 Hz contacts differ from the raw trace",
        )


def verify_pixels(rows, report, expected, size, label):
    """Reconstruct motion support and all descriptive comparisons from the per-frame table."""
    require(
        set(report) == set(expected) and len(rows) == len(expected) * size,
        label + " camera count",
    )
    for camera in expected:
        m = report[camera]
        tag = label + " " + camera
        sub = [r for r in rows if r["camera"] == camera]
        require(
            m["n"] == size and [int(r["sample_id"]) for r in sub] == list(range(size)),
            tag + " sample IDs",
        )
        means = np.array([float(r["mae_rgb8"]) for r in sub])
        maxima = np.array([int(r["max_channel_difference"]) for r in sub])
        require(
            np.all((means >= 0) & (means <= maxima) & (maxima <= 255)),
            tag + " RGB8 limits",
        )
        require(
            np.allclose(
                [means.mean(), np.percentile(means, 95), means.max()],
                [m["mae"], m["p95_mae"], m["worst_mae"]],
                rtol=0,
                atol=1e-8,
            )
            and means.argmax() == m["worst_sample"]
            and maxima.max() == m["peak_channel"],
            tag + " error statistics",
        )

        def neighbours(field, previous):
            require(sub[0 if previous else -1][field] == "", tag + " missing boundary")
            values = np.array(
                [float(r[field]) for r in (sub[1:] if previous else sub[:-1])]
            )
            require(
                ((values >= 0) & (values <= 255)).all(), tag + " RGB8 neighbour range"
            )
            return values

        prev = neighbours("previous_mae", True)
        nxt = neighbours("next_mae", False)
        left = neighbours("candidate_previous_mae", True)
        right = neighbours("candidate_next_mae", False)
        require(np.array_equal(left, right), tag + " inconsistent adjacent pairs")
        valid = (left[:-1] > 0.5) & (right[1:] > 0.5)
        triples = np.column_stack((prev[:-1], means[1:-1], nxt[1:]))[valid]
        hits = int(np.sum(triples[:, 1] < np.minimum(triples[:, 0], triples[:, 2])))
        require(
            m["distinguishable"] == len(triples) and m["zero_lag_nearest"] == hits,
            tag + " neighbour counts",
        )
        require(
            (not len(triples) and m["lag_medians"] is None)
            or (
                len(triples)
                and np.allclose(
                    np.median(triples, axis=0), m["lag_medians"], rtol=0, atol=1e-8
                )
            ),
            tag + " neighbour statistics",
        )


def verify_probe(root, profile):
    """Check the interactive display against the original per-stage sampling windows."""
    with ZipFile(root / "probe.zip") as z:
        d = json.loads(z.read("measurements.json"))
        timing = json.loads(z.read("timing.json"))
        samples = list(
            csv.DictReader(TextIOWrapper(z.open("telemetry.csv"), encoding="utf-8"))
        )
    html = (root / "diagnosis.html").read_text(encoding="utf-8")
    displayed = json.loads(html.split('id="data">', 1)[1].split("</script>", 1)[0])
    require(displayed == d, "Probe page and archive disagree")
    require(
        d["status"] == "complete"
        and d["scene"] == profile
        and [s["products"] for s in d["stages"]] == [0, 0, 1, 2, 3, 3]
        and [s["stage"] for s in d["stages"]]
        == ["scene", "preview", "one", "two", "three", "encode"]
        and d["stages"][1]["viewport_calls"] >= 18
        and d["stages"][1]["events"] == d["stages"][1]["viewport_events"] >= 5
        and len({s["tick"] for s in d["stages"]}) == 1,
        "Invalid public probe stages",
    )
    t = np.array([int(s["monotonic_ns"]) for s in samples], dtype=np.int64)
    mem = np.array([float(s["device_mib"]) for s in samples])
    require(
        len(t) == d["readings"]
        and np.all(np.diff(t) > 0)
        and max(mem) == d["device_peak_mib"],
        "Probe telemetry mismatch",
    )
    events = [["process", timing["start_ns"]]]
    for name, ns in timing["events"]:
        if name not in ("settled", events[-1][0]):
            events.append([name, ns])
    events.append(["end", timing["start_ns"] + round(d["duration_s"] * 1e9)])
    require(len(events) == len(d["phases"]) + 1, "Missing probe phases")
    peaks = {}
    for phase, (name, a), (_, b) in zip(d["phases"], events, events[1:]):
        v = mem[(t >= a) & (t < b)]
        peaks[name] = float(v.max()) if len(v) else None
        require(
            phase["stage"] == name
            and b >= a
            and phase["wall_s"] == (b - a) / 1e9
            and phase["n"] == len(v)
            and phase["peak_mib"] == peaks[name]
            and phase["tail_mib"] == (float(v[-5:].mean()) if len(v) else None),
            "Bad probe phase " + name,
        )
    previous = None
    for stage in d["stages"]:
        key = "empty" if stage["stage"] == "scene" else stage["stage"]
        require(
            stage["peak"] == peaks[key]
            and stage["delta"]
            == (None if previous is None else stage["settled"] - previous),
            "Bad probe display " + key,
        )
        previous = stage["settled"]
    print("Verified", len(t), "device samples across", len(d["phases"]), "probe phases")


def verify_offline(root):
    with (
        ZipFile(root / "desk-sample.zip") as demo,
        ZipFile(root / "offline-1280.zip") as z,
    ):
        d = json.loads(z.read("summary.json"))
        require(
            d == json.loads((root / "offline-1280.json").read_text(encoding="utf-8")),
            "Two different resolution summaries",
        )
        require(
            d["source"]
            == json.loads(demo.read("desk/manifest.json"))["trajectory_sha256"],
            "Resolution study used a different recording",
        )
        require(
            len(d["camera_specs"]) == 3
            and all(c["resolution"] == [1280, 960] for c in d["camera_specs"]),
            "Unexpected resolution",
        )
        values = {(r["pair"], r["group"]): r for r in d["attempts"]}
        require(
            len(values) == len(d["attempts"]) == d["repeats"] * 2,
            "Missing or duplicate runs",
        )
        for i in range(1, d["repeats"] + 1):
            base = f"pair-{i:02d}/"
            for g in "EF":
                r = values[i, g]
                require(
                    r["ok"]
                    and r["decoded"] == d["samples"] * 3
                    and len(r["worker_s"]) == (3 if g == "E" else 1),
                    base + "Incomplete run",
                )
                with z.open(base + g + "/telemetry.csv") as f:
                    lines = list(csv.DictReader(TextIOWrapper(f, encoding="utf-8")))
                require(
                    r["device_peak_mib"] == max(float(v["device_mib"]) for v in lines)
                    and len(lines) == r["readings"],
                    base + "Device sample mismatch",
                )
            diff = json.loads(z.read(base + "differences.json"))
            with z.open(base + "pixels.csv") as f:
                pixels = list(csv.DictReader(TextIOWrapper(f, encoding="utf-8")))
            require(
                set(diff) == {s["id"] for s in d["camera_specs"]}
                and len(pixels) == d["samples"] * 3,
                base + "Camera list mismatch",
            )
            for cam in diff:
                rows = [row for row in pixels if row["camera"] == cam]
                require(
                    [int(row["sample_id"]) for row in rows] == list(range(d["samples"]))
                    and abs(
                        np.mean([float(row["mae_rgb8"]) for row in rows])
                        - diff[cam]["mae"]
                    )
                    < 1e-8,
                    base + cam + " per-frame differences",
                )
        for key in ("device_peak_mib", "wall_s"):
            result = [
                100 * (1 - values[i, "E"][key] / values[i, "F"][key])
                for i in range(1, d["repeats"] + 1)
            ]
            require(
                np.allclose(result, d["paired_reduction_percent"][key]),
                "Resolution pairs mismatch",
            )
            for g in "EF":
                require(
                    median(r[key] for r in d["attempts"] if r["group"] == g)
                    == d["medians"][g][key],
                    "Resolution median mismatch",
                )
            print(
                "1280 × 960, offline only",
                key,
                "paired median reduction",
                round(median(result), 4),
                "%",
            )


def verify_attempt_counts(data):
    """Recompute denominators. A missing end time makes full cost unknown."""
    p = data["protocol"]
    rows = data["attempts"]
    groups = set("ABCDEF") | {"C-E"}
    require({r["group"] for r in rows} == groups, "Unexpected attempt group")
    for g in groups:
        group = [r for r in rows if r["group"] == g]
        passed = [r for r in group if r["qualified"]]
        costs = [r.get("wall_s") for r in group]
        summary = data["aggregates"][g]
        rate = summary["seconds_per_eligible"]
        require(
            sorted(r["pair"] for r in passed) == list(range(1, p["repeat"] + 1))
            and summary["eligible"] == len(passed)
            and summary["attempts"] == len(group)
            and (
                rate is None
                if None in costs
                else rate is not None and abs(rate - sum(costs) / len(passed)) < 1e-8
            ),
            "Incorrect attempt count or total cost for " + g,
        )


def verify_interrupted(archive, row, base):
    if "prior_chain" in row and (row["group"] == "C-E" or row["status"] == "unpaired"):
        prefix = base + row["prior_chain"] + "/"
        with archive.open(prefix + "telemetry.csv") as f:
            partial = list(csv.DictReader(TextIOWrapper(f, encoding="utf-8")))
        times = [int(r["monotonic_ns"]) for r in partial]
        require(
            len(times) > 1
            and min(np.diff(times)) > 0
            and all(r["gpu_uuid"] == "device-0" and "unix_s" not in r for r in partial)
            and not row["qualified"],
            "Invalid prior chain",
        )
        if row["group"] == "C-E":
            require(
                row.get("wall_s") is None and row["status"] == "incomplete",
                "An interrupted chain has no measured end time",
            )
            print(
                base,
                "partial trace spans",
                round((times[-1] - times[0]) * 1e-9, 3),
                "s",
            )
        else:
            journal = json.loads(archive.read(prefix + "attempt.json"))
            require(
                journal["status"] == "complete"
                and all(row[k] == v for k, v in journal.items() if k != "status")
                and len(times) == journal["readings"]
                and journal["device_peak_mib"]
                == max(float(x["device_mib"]) for x in partial),
                "Unpaired attempt metadata differs",
            )
        return
    start = row["start_ns"]
    prefix = base + f"interrupted-{start}/"
    require(
        row["status"] == "incomplete"
        and not row["qualified"]
        and row["group"] in tuple("ABCDEF")
        and row.get("wall_s") is None
        and json.loads(archive.read(prefix + "attempt.json"))
        == {k: row[k] for k in ("group", "seed", "status", "start_ns")},
        "Missing or changed interrupted attempt",
    )
    with archive.open(prefix + "telemetry.csv") as f:
        partial = list(csv.DictReader(TextIOWrapper(f, encoding="utf-8")))
    times = [int(r["monotonic_ns"]) for r in partial]
    require(
        len(times) >= 2
        and start <= times[0]
        and min(np.diff(times)) > 0
        and all(
            r["gpu_uuid"] == "device-0"
            and "unix_s" not in r
            and 0 <= float(r["device_mib"]) < np.inf
            for r in partial
        ),
        "Invalid interrupted telemetry",
    )
    events = json.loads(archive.read(prefix + "progress.json"))
    for event in events:
        key = "sample" if event["stage"] == "render" else "completed"
        require(
            event["stage"] in ("capture", "render")
            and start <= event["monotonic_ns"] <= times[-1] + 1e9
            and 0 <= event[key] <= event["total"],
            "Invalid worker checkpoint",
        )
    print(
        base,
        "interrupted after at least",
        round((times[-1] - start) * 1e-9, 3),
        "s. Excluded from paired statistics.",
    )


def verify(root, profile=None):
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    scene = summary["protocol"]["scene"]
    require(
        scene in (DESK, handover.PROFILE) and profile in (None, scene),
        "Wrong benchmark scene",
    )
    panda = scene == handover.PROFILE
    files = set()
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        sha, name = line.split("  ", 1)
        require(
            name not in files
            and Path(name).name == name
            and digest(root / name) == sha,
            "Unexpected file or content change " + name,
        )
        files.add(name)
    required = {
        "summary.json",
        "measurements.zip",
        "attempts.csv",
        "report.html",
        "memory.svg",
        "cost.svg",
        "control.svg",
    }
    if (root / "calibration.zip").is_file():
        required.update({"calibration.zip", "calibration.json"})
    if (root / "reserve.zip").is_file():
        required.update({"reserve.zip", "reserve.json", "reserve.html"})
    if (root / "mujoco.json").is_file() or (root / "mujoco.zip").is_file():
        from check_panda_host import verify as verify_mujoco

        required.update({"mujoco.json", "mujoco.zip"})
        verify_mujoco(root / "mujoco.zip")
    if (root / "panda-sample.zip").is_file():
        required.update({"panda-sample.zip", "showcase.html"})
        if (root / "loader.json").is_file():
            required.add("loader.json")
        verify_panda_sample(root, summary["protocol"]["asset"])
    if (root / "desk-sample.zip").is_file():
        required.update({"desk-sample.zip", "showcase.html"})
    if (root / "offline-1280.zip").is_file():
        required.update({"offline-1280.zip", "offline-1280.json"})
    if (root / "probe.zip").is_file() or (root / "diagnosis.html").is_file():
        required.update({"probe.zip", "diagnosis.html"})
        verify_probe(root, scene)
    require(required == files, "Missing or unexpected public evidence hashes")
    with ZipFile(root / "measurements.zip") as z:
        if "snapshot/source-hashes.json" in z.namelist():
            snapshot = json.loads(z.read("snapshot/source-hashes.json"))
            for name, value in snapshot.items():
                require(
                    sha256(z.read("snapshot/" + name)).hexdigest() == value,
                    "Capture source mismatch",
                )
        data = json.loads(z.read("summary.json"))
        require(
            data == summary
            and z.read("attempts.csv") == (root / "attempts.csv").read_bytes(),
            "Two different summaries",
        )
        p = data["protocol"]
        require(
            data["comparable"]
            and not data["issues"]
            and p["repeat"] >= 3
            and p["steps"] == 3600
            and len(z.namelist()) == len(set(z.namelist())),
            "An incomplete suite cannot substantiate a comparison",
        )
        verify_attempt_counts(data)
        width = p["cameras"][0]["resolution"][0]
        require(
            p["cameras"] == training_views("panda" if panda else "desk", width)
            and (p["physics_hz"], p["control_hz"], p["sample_hz"]) == (120, 60, 5),
            "Unexpected camera or timing protocol",
        )
        print(scene, "three cameras at", *p["cameras"][0]["resolution"])
        if "calibration.zip" in files:
            with ZipFile(root / "calibration.zip") as calibration:
                proof = json.loads(calibration.read("summary.json"))
            require(
                proof
                == json.loads((root / "calibration.json").read_text(encoding="utf-8"))
                and all(proof["settings"][k] == p[k] for k in ("cameras", "quality")),
                "Calibration and experiment differ",
            )
        threshold = p["deadline_ms"] + p["tolerance_ms"]
        out = {}
        captures = {}
        for row in data["attempts"]:
            i, g = row["pair"], row["group"]
            base = f"pair-{i:02d}/{g}/"
            if not row["qualified"]:
                require(
                    1 <= i <= p["repeat"] and row["seed"] == p["seeds"][i - 1],
                    "Interrupted attempt does not belong to this trial",
                )
                verify_interrupted(z, row, base)
                if panda and g == "C" and row["status"] == "unpaired":
                    prefix = base + row["prior_chain"] + "/"
                    original, retry = [
                        np.load(BytesIO(z.read(d + "trace.npy")), allow_pickle=False)
                        for d in (prefix, base)
                    ]
                    verify_handover(original, row, p["steps"], "previous capture")
                    with z.open(prefix + "controls.csv") as f:
                        events = list(
                            csv.DictReader(TextIOWrapper(f, encoding="utf-8"))
                        )
                    require(
                        len(events) == p["steps"]
                        and np.all(
                            np.diff([int(r["physics_step"]) for r in events]) == 2
                        )
                        and row["physical_steps"] == 2 * p["steps"],
                        "Incomplete previous capture",
                    )
                    comparison = panda_differences(original, retry)
                    print(
                        base,
                        "prior capture compared with retry",
                        "matched" if comparison["pass"] else "different",
                        "(excluded from paired statistics)",
                    )
                continue
            require(
                (i, g) not in out and row["qualified"] and row["status"] == "complete",
                "Unexpected or duplicate trial",
            )
            with z.open(base + "telemetry.csv") as f:
                values = list(csv.DictReader(TextIOWrapper(f, encoding="utf-8")))
            peak = max(float(r["device_mib"]) for r in values)
            require(
                peak == row["device_peak_mib"] and len(values) == row["readings"],
                base + "telemetry mismatch",
            )
            out[i, g] = (peak, row["wall_s"])
            if g in ("A", "B", "C", "D"):
                captures[i, g] = row
                with z.open(base + "controls.csv") as f:
                    events = list(csv.DictReader(TextIOWrapper(f, encoding="utf-8")))
                periods = np.diff([int(r["begin_ns"]) for r in events]) * 1e-6
                require(
                    len(periods) == p["steps"] - 1 and np.min(periods) > 0,
                    base + "control count",
                )
                require(
                    np.allclose(
                        np.percentile(periods, [50, 95, 99]),
                        [row[f"p{k}_ms"] for k in [50, 95, 99]],
                    )
                    and abs(
                        np.mean(periods > threshold) - row["deadline_miss_fraction"]
                    )
                    < 1e-9,
                    base + "timing mismatch",
                )
                require(
                    sum(int(r["sample_id"]) >= 0 for r in events) == row["samples"],
                    base + "sample count",
                )
                require(
                    np.all(np.diff([int(r["physics_step"]) for r in events]) == 2),
                    base + "physics steps",
                )
                require(
                    all(x["success"] and x["released"] for x in row["transfers"])
                    and len(row["transfers"]) == (6 if panda else 9)
                    and row["physical_steps"] == 2 * p["steps"]
                    and row["samples"] == p["steps"] // 12,
                    base + "task",
                )
        for i in range(1, p["repeat"] + 1):
            path = f"pair-{i:02d}/"
            traces = {
                g: np.load(BytesIO(z.read(path + g + "/trace.npy")), allow_pickle=False)
                for g in "ABCD"
            }
            if panda:
                for group, trace in traces.items():
                    verify_handover(trace, captures[i, group], p["steps"], path + group)
            for reference, g in ("AB", "AC", "AD", "BC"):
                ref, x = traces[reference], traces[g]
                if panda:
                    measured = panda_differences(ref, x)
                    recorded = data["evidence"][i - 1]["motion"][reference + "-" + g]
                    require(
                        measured["pass"] and measured["events_exact"],
                        path + "Panda drift",
                    )
                    for field, value in measured.items():
                        if type(value) is float:
                            # BLAS rounding near acos(1) can change the last microdegrees.
                            tol = 1e-5 if field.endswith("_deg") else 1e-12
                            require(abs(recorded[field] - value) < tol, path + field)
                        else:
                            require(recorded[field] == value, path + field)
                else:
                    require(
                        x.shape == ref.shape == (p["steps"], 30)
                        and np.isfinite(x).all()
                        and np.isfinite(ref).all(),
                        path + "trajectory size",
                    )
                    require(
                        np.array_equal(ref[:, :10], x[:, :10])
                        and np.array_equal(ref[:, 27:], x[:, 27:]),
                        path + "commands or events",
                    )
                    require(
                        np.max(abs(x[:, 10:20] - ref[:, 10:20])) <= 0.001
                        and np.linalg.norm(x[:, 20:23] - ref[:, 20:23], axis=1).max()
                        <= 0.001,
                        path + "motion",
                    )
                    u, v = x[:, 23:27], ref[:, 23:27]
                    ang = 2 * np.degrees(
                        np.arccos(
                            np.clip(
                                abs(np.sum(u * v, axis=1))
                                / (
                                    np.linalg.norm(u, axis=1)
                                    * np.linalg.norm(v, axis=1)
                                ),
                                0,
                                1,
                            )
                        )
                    )
                    require(np.max(ang) <= 0.5, path + "rotation")
                recorded = data["evidence"][i - 1]["motion"][reference + "-" + g]
                require(
                    recorded["pass"]
                    and recorded["events_exact"]
                    and recorded["commands_exact"]
                    and recorded["physical_steps_delta"] == 0
                    and all(recorded["success_pair"]),
                    path + "reported motion mismatch",
                )
            for key in ("A-E", "B-E", "A-B", "E-F"):
                with z.open(path + "pixels-" + key + ".csv") as f:
                    rows = list(csv.DictReader(TextIOWrapper(f, encoding="utf-8")))
                report = data["evidence"][i - 1]["pixels"][key]
                verify_pixels(
                    rows,
                    report,
                    [c["id"] for c in p["cameras"]],
                    int(p["sample_hz"] * p["sim_seconds"]),
                    path + key,
                )
        contrasts = data["paired_reduction_percent"]
        require(
            {"A→C-E", "B→C-E"} <= contrasts.keys(),
            "Missing matched and full-rate preview comparisons",
        )
        for contrast, stats in contrasts.items():
            first, second = contrast.split("→")
            for j, key in enumerate(("device_peak_mib", "wall_s")):
                values = [
                    100 * (1 - out[i, second][j] / out[i, first][j])
                    for i in range(1, p["repeat"] + 1)
                ]
                expected = stats[key]
                require(
                    len(values) == expected["n"]
                    and all(
                        abs(fn(values) - expected[k]) < 1e-8
                        for k, fn in (("min", min), ("median", median), ("max", max))
                    ),
                    "Paired statistic mismatch",
                )
                if second == "C-E":
                    print(
                        first,
                        "to",
                        second,
                        key,
                        "paired median reduction",
                        round(median(values), 4),
                        "%",
                    )
    if (root / "offline-1280.zip").is_file():
        verify_offline(root)
    print(
        "Verified",
        len(out),
        "runs and chains. Full image decoding requires raw RGB files.",
    )
    if (root / "hires").is_dir():
        verify(root / "hires", scene)
    if (root / "panda").is_dir():
        verify(root / "panda", handover.PROFILE)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", nargs="?", default=Path("docs/results"), type=Path)
    verify(p.parse_args().root)
