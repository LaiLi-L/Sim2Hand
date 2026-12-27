"""Audit a real camera budget stop followed by state-only capture and serial RGB.

No artificial allocation or reduced-quality fallback. The reserve is a decision
threshold, not a driver limit. Only worker lifetimes are measured here. For
continuous end-to-end time and peak measurements use the paired A–F protocol.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from sim2hand.adapters.isaac.handover import PROFILE, training_views
from sim2hand.bench import read
from sim2hand.diagnosis import payload, write_probe
from sim2hand.episode import metadata
from sim2hand.evidence import panda_differences
from sim2hand.inspect import require
from sim2hand.render import inspect_render, quality, version_path
from sim2hand.storage import write_json
from package_results import STOCK, anonymous_csv
from verify_host import compare as compare_host
from verify_results import verify_handover, verify_trace_rows


def telemetry(rows, label):
    values = list(csv.DictReader(io.StringIO(rows)))
    require(
        len(values) > 1 and all(row["gpu_uuid"] == "device-0" for row in values),
        label + " device",
    )
    t = np.array([int(row["monotonic_ns"]) for row in values])
    used = np.array([float(row["device_mib"]) for row in values])
    free = np.array([float(row["free_mib"]) for row in values])
    require(
        np.all(np.diff(t) > 0) and np.isfinite([used, free]).all(), label + " telemetry"
    )
    return dict(
        n=len(t),
        peak_mib=float(used.max()),
        minimum_free_mib=float(free.min()),
        max_gap_ms=float(np.diff(t).max() * 1e-6),
    )


def check(data):
    p = data["probe"]
    gate = p["gate"]
    require(
        p["status"] == "budget_stop"
        and p["scene"] == PROFILE
        and p["stopped"] in ("two", "three")
        and gate["free"] < p["reserve"] + gate["margin"]
        and gate["disk"] >= gate["disk_limit"]
        and not data["oom_observed"],
        "A camera must have been stopped by the memory reserve",
    )
    stages = p["stages"]
    products = 1 if p["stopped"] == "two" else 2
    require(
        [s["stage"] for s in stages]
        == ["scene", "preview", "one", "two"][: 2 + products]
        and [s["products"] for s in stages] == [0, 0, *range(1, products + 1)]
        and all(s["ids"] == ["high", "left"][: s["products"]] for s in stages)
        and len({s["tick"] for s in stages}) == 1
        and all(
            stage["delta"] == stage["settled"] - previous["settled"]
            for previous, stage in zip(stages, stages[1:])
        )
        and gate["margin"] == max(0.0, stages[-1]["delta"])
        and stages[1]["viewport_events"] >= 5,
        "Probe evidence incomplete",
    )
    require(
        [c["id"] for c in p["cameras"]] == ["high", "left", "right"]
        and all(
            c["size"] == [1280, 960]
            and not c["live"]
            and c["consumers"] == ["training"]
            for c in p["cameras"]
        ),
        "Live input or camera mismatch",
    )
    workers = data["workers"]
    require(
        [w["cameras"] for w in workers] == [[], ["high"], ["left"], ["right"]]
        and workers[0]["preview_frames"] > 0
        and data["decoded"] == 300
        and data["quality"] == quality(PROFILE),
        "Unexpected capture or camera plan",
    )
    for w in workers:
        require(
            w["reserve_mib"] == p["reserve"]
            and w["requested_products"] == len(w["cameras"])
            and w["samples"] == 100
            and w["minimum_free_mib"] >= p["reserve"],
            "A worker changed the reserve, lost samples or crossed the measured threshold",
        )


def pack(probe, source, rgb, out, bare=None):
    capture = read(source / "capture.json")
    diag = read(probe / "diagnosis.json")
    info = inspect_render(rgb)
    v = version_path(rgb)
    meta = metadata(source)
    log = read(rgb / "last-run.json")
    index = read(v / "index.json")
    recipe = index["recipe"]
    specs = training_views(1280)
    require(
        meta == metadata(v / "episode")
        and meta["scene"]["asset"] == STOCK
        and meta["scene"]["profile"] == PROFILE
        and meta["scene"]["cameras"]
        == recipe["cameras"]
        == diag["result"]["specs"]
        == specs
        and meta["plan"]["requested"]["preset"] == "low-vram"
        and not meta["scene"]["diagnostic"]
        and not capture.get("preview_sha256")
        and recipe["mode"] == "serial"
        and info["render_id"] == log["render_id"] == v.name
        and captures_ok(capture),
        "Use the complete 20 s built-in Panda task, with no extra viewport readback",
    )
    workers = [capture] + [s["worker"] for s in log["stages"] if "worker" in s]
    require(len(workers) == 4, "Expected a fresh capture and three new camera workers")
    probe_dir = probe / "logs" / Path(diag["jobdir"]).name
    request = read(probe_dir / "request.json")
    require(
        request.get("variant") == "panda"
        and not request.get("restorer")
        and request["specs"] == specs,
        "Probe scene changed",
    )
    data = dict(
        schema="s2h.reserve.v1",
        probe=payload(diag),
        oom_observed=diag["result"]["oom_observed"],
        workers=[],
        render_id=v.name,
        decoded=info["decoded"],
        quality=recipe["quality"],
        trajectory_sha256=meta["trajectory_sha256"],
        task={k: capture["result"][k] for k in ("success", "contacts", "transfers")},
        scope="One staged memory gate and four independent workers. Sampled device-wide minima and peaks. No physical OOM test.",
    )
    tables = {}
    for i, worker in enumerate(workers):
        folder = (source if i == 0 else rgb) / "logs" / Path(worker["jobdir"]).name
        req = read(folder / "request.json")
        result = worker["result"]
        require(
            worker["ok"]
            and result["ok"]
            and not worker["error"]
            and all(
                req[k] == request[k]
                for k in (
                    "gpu_uuid",
                    "version",
                    "graphics",
                    "reserve_mib",
                    "disk_mib",
                    "variant",
                )
            )
            and req["specs"] == ([] if i == 0 else [specs[i - 1]]),
            "Different device, software or camera specification",
        )
        rows = anonymous_csv(folder / "telemetry.csv")
        tables[f"worker-{i}.csv"] = rows
        metrics = telemetry(rows, f"worker {i}")
        require(
            metrics["peak_mib"] == worker["device_peak_mib"]
            and metrics["n"] == worker["readings"],
            "Telemetry and worker log differ",
        )
        data["workers"].append(
            dict(
                cameras=result["camera_ids"],
                requested_products=len(result["training_products"]),
                reserve_mib=req["reserve_mib"],
                samples=result["samples"],
                preview_frames=result.get("preview_frames"),
                **metrics,
            )
        )
    if bare:
        comparison = compare_host(source, bare)
        bare_run = read(bare / "capture.json")
        require(
            comparison["pass"] and bare_run["result"]["samples"] == 0,
            "The recorder changed the host trajectory",
        )
        data["without_recorder"] = comparison
    check(data)
    out.mkdir(parents=True, exist_ok=True)
    write_probe(diag, out / "reserve.html")
    write_json(out / "reserve.json", data)
    with ZipFile(out / "reserve.zip", "w", compression=ZIP_DEFLATED) as z:
        z.write(out / "reserve.json", "summary.json")
        z.writestr("probe.csv", anonymous_csv(probe_dir / "telemetry.csv"))
        for key, body in tables.items():
            z.writestr(key, body)
        z.write(
            source / "logs" / Path(capture["jobdir"]).name / "trace.npy", "trace.npy"
        )
        if bare:
            z.write(
                bare / "logs" / Path(bare_run["jobdir"]).name / "trace.npy", "bare.npy"
            )
        z.write(rgb / "render.json", "rgb/render.json")
        for key in (
            "images.hdf5",
            "index.json",
            "episode/manifest.json",
            "episode/trajectory.hdf5",
        ):
            z.write(v / key, f"rgb/versions/{v.name}/{key}")
    verify(out, images=True)


def captures_ok(run):
    result = run["result"]
    return (
        result["success"]
        and result["controls"] == 1200
        and result["physical_steps"] == 2400
        and result["samples"] == 100
        and not result["training_products"]
    )


def verify(root, images=False):
    data = read(root / "reserve.json")
    check(data)
    tok = data["render_id"]
    require(
        len(tok) == 64 and all(c in "0123456789abcdef" for c in tok),
        "Invalid render ID",
    )
    html = (root / "reserve.html").read_text(encoding="utf8")
    require(
        json.loads(html.split('id="data">', 1)[1].split("</script>", 1)[0])
        == data["probe"],
        "Different probe display",
    )
    with ZipFile(root / "reserve.zip") as z:
        files = {
            f"rgb/versions/{tok}/" + name
            for name in (
                "images.hdf5",
                "index.json",
                "episode/manifest.json",
                "episode/trajectory.hdf5",
            )
        }
        files.update(
            {
                "rgb/render.json",
                "probe.csv",
                "trace.npy",
                "summary.json",
                *(f"worker-{i}.csv" for i in range(4)),
            }
        )
        if "without_recorder" in data:
            files.add("bare.npy")
        require(
            set(z.namelist()) == files
            and len(z.namelist()) == len(files)
            and sum(f.file_size for f in z.infolist()) < 192 * 1024**2
            and json.loads(z.read("summary.json")) == data,
            "Unexpected reserve archive",
        )
        probe = telemetry(z.read("probe.csv").decode("utf8"), "probe")
        require(
            probe["peak_mib"] == data["probe"]["device_peak_mib"]
            and probe["n"] == data["probe"]["readings"],
            "Probe peak mismatch",
        )
        for i, w in enumerate(data["workers"]):
            stats = telemetry(z.read(f"worker-{i}.csv").decode("utf8"), str(i))
            require(all(stats[k] == w[k] for k in stats), "Worker telemetry mismatch")
        trace = np.load(io.BytesIO(z.read("trace.npy")), allow_pickle=False)
        verify_handover(trace, data["task"], 1200, "reserve")
        verify_trace_rows(trace, z.read(f"rgb/versions/{tok}/episode/trajectory.hdf5"))
        if "without_recorder" in data:
            bare = np.load(io.BytesIO(z.read("bare.npy")), allow_pickle=False)
            published = data["without_recorder"]
            diff = panda_differences(trace, bare)
            require(
                diff["pass"]
                and published["steps"] == 2400
                and published["controls"] == 1200
                and published["physical_steps_delta"] == 0
                and all(
                    abs(published[k] - v) <= 0.000005
                    if k.endswith("_deg")
                    else published[k] == v
                    for k, v in diff.items()
                ),
                "Unreproducible bare host comparison",
            )
        if images:
            with TemporaryDirectory() as folder:
                z.extractall(folder)
                sample = Path(folder) / "rgb"
                v = version_path(sample)
                report = inspect_render(sample)
                meta = metadata(v / "episode")
                recipe = read(v / "index.json")["recipe"]
                require(
                    report["decoded"] == data["decoded"]
                    and report["render_id"] == tok
                    and meta["trajectory_sha256"] == data["trajectory_sha256"]
                    and meta["scene"]["asset"] == STOCK
                    and recipe["quality"] == data["quality"]
                    and recipe["mode"] == "serial"
                    and recipe["cameras"] == training_views(1280),
                    "Reserve episode or JPEGs changed",
                )
    print(
        "Stopped before",
        data["probe"]["stopped"],
        "reserve",
        data["probe"]["reserve"],
        "MiB",
        "worker peaks",
        [round(w["peak_mib"], 1) for w in data["workers"]],
        "decoded" if images else "recorded",
        data["decoded"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--pack", type=Path, nargs=3, metavar=("PROBE", "STATE", "RGB"))
    p.add_argument(
        "--bare", type=Path, help="Also include the matched run without recording"
    )
    args = p.parse_args()
    if args.bare and not args.pack:
        p.error("--bare requires --pack")
    if args.pack:
        pack(*args.pack, args.directory, args.bare)
    else:
        verify(args.directory, images=True)
