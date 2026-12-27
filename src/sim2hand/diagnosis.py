"""Portable, offline reports for a visible Isaac camera allocation probe."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

from .config import Config
from .inspect import require
from .report import output_paths, write_page
from .telemetry import phase_costs

ADVICE = {
    "preview": "Keep the viewport for manual control. For scripted work, try minimal and measure again.",
    "one": "Test one camera in a separate process before adding more. A single view must fit.",
    "more": "Render training-only cameras one at a time. Keep views used by the operator or policy live.",
    "encode": "Check disk space and encoding speed. Limit queued frames before changing image quality.",
    "scene": "Check startup memory, competing workloads and scene assets before adding cameras.",
}

PRESSURE = {
    "products": "RenderProduct count grew with a fixed camera list. Check sensor creation and release on reset.",
    "growth": "Device memory rose across all four windows. Repeat with fewer views and check retained GPU tensors and other processes.",
    "encoding": "Mean compression plus write time exceeds the target period. JPEG encoding took the larger share. Bound queued frames.",
    "disk": "Mean compression plus write time exceeds the target period. File writes took the larger share. Test a faster local folder.",
    "cadence": "The measured synchronous camera cycle exceeds the real-time target. Keep mandatory inputs live and defer training-only views.",
    "waited": "The state writer actually blocked capture. Check disk throughput and queue limits before increasing the sampling rate.",
}


def summarize_probe(run):
    """Enrich a fresh launch only. Never follow paths from a report opened in Studio."""
    work = Path(run["jobdir"])
    env = json.loads((work / "environment.json").read_text(encoding="utf-8"))
    gpu = next(g for g in env["gpu"] if g["index"] == env["selected_gpu"])
    run["device"] = {k: gpu[k] for k in ("name", "total_mib", "driver")}
    run["kit_version"] = env["isaac_version"]
    run["phases"] = phase_costs(work)
    result = run["result"]
    levels = result["levels"]
    for level in levels:
        if level["stage"] == "preview":
            count = level["product_events"].get(level.get("viewport_product"), 0)
            require(
                count >= 5 and count == level.get("viewport_events"),
                "No verified preview frames for this probe",
            )
    for prev, current in zip(levels, levels[1:]):
        current["delta_mib"] = current["device_mib"] - prev["device_mib"]
    stage = (
        result.get("stopped_before")
        or max(levels[1:], key=lambda x: x["delta_mib"], default=levels[0])["stage"]
    )
    if result.get("gate", {}).get("disk_mib", float("inf")) < result.get("disk_mib", 0):
        stage = "encode"
    run["focus"] = stage if stage in ADVICE else "more"
    run["advice"] = ADVICE[run["focus"]]
    observations = run["observations"] = []
    if "setup" in run:
        setup = run["setup"]
        observations.append(
            f"Host setup before attach · {setup['duration_s']:.1f} s · "
            f"{setup['device_peak_mib']:.0f} MiB sampled device peak. "
            "Probe measured separately."
        )
    press = result.get("pressure")
    if press:
        observations.append(
            f"{press['samples']} camera groups · target {press['target_hz']:g} Hz · "
            f"mean read {press['times']['read_ms']['mean']:.1f} ms · "
            f"encode + write {press['times']['write_ms']['mean']:.1f} ms · "
            f"device trend {press['device']['status']}"
        )
        observations.extend(PRESSURE[k] for k in press["codes"])
    if run.get("capture", {}).get("writer", {}).get("status") == "waited":
        observations.append(PRESSURE["waited"])
    run["scope"] = (
        "Visible Kit window. Device total. Changes include caches and other applications."
    )
    return run


def payload(run):
    """Allowlist measurements. No working directory, scene file, GPU UUID, or client list."""
    result = run["result"]
    levels = result["levels"]
    require(
        run.get("ok")
        and result.get("status") in ("complete", "budget_stop")
        and isinstance(levels, list)
        and levels,
        "Invalid probe result",
    )
    phases = {p["stage"]: p for p in run["phases"]}
    data = {
        k: run.get(k)
        for k in (
            "device_peak_mib",
            "duration_s",
            "readings",
            "target_ms",
            "max_gap_ms",
            "estimated_missed",
            "graphics",
            "kit_version",
            "focus",
        )
    }
    device = run.get("device") or {}
    data["device"] = {k: device.get(k) for k in ("name", "total_mib", "driver")}
    data.update(
        status=result["status"],
        reserve=result.get("reserve_mib"),
        stopped=result.get("stopped_before"),
        scene=result.get("scene", "cartesian_desk_1"),
        stages=[],
        phases=[],
    )
    # Early public-desk runs stored camera specs only on the corresponding levels.
    specs = result.get("specs") or max(
        (level.get("specs", []) for level in levels), key=len
    )
    plan = Config().resolve(specs)["cameras"]
    if result.get("plan"):
        for name, view in plan.items():
            declared = result["plan"][name]
            if declared["effective"] == "live":
                view["effective"] = "live"
            view["consumers"] = list(
                dict.fromkeys(view["consumers"] + declared["consumers"])
            )
    if "pressure" in result:
        from .pressure import window

        rows = levels[-1]["observations"]
        require(
            len(rows) <= 600 and levels[-1]["stage"] == "encode",
            "Invalid camera window",
        )
        data["pressure"] = window(rows, result["pressure"]["target_hz"])
        data["pressure"]["trace"] = [v["device_mib"] for v in rows]
    if "setup" in run:
        data["setup"] = {k: run["setup"][k] for k in ("duration_s", "device_peak_mib")}
    if "capture" in run:
        writer = run["capture"]["writer"]
        data["writer"] = {
            key: writer.get(key)
            for key in (
                "peak_frames",
                "frame_limit",
                "peak_bytes",
                "byte_limit",
                "waits",
                "max_wait_s",
                "status",
            )
        }
        trend = run["capture"]["capture_memory"]
        data["capture_memory"] = {
            key: trend.get(key) for key in ("status", "samples", "delta_mib", "span_s")
        }
    data["cameras"] = [
        dict(
            id=s["id"],
            size=s["resolution"],
            live=plan[s["id"]]["effective"] == "live",
            consumers=plan[s["id"]]["consumers"],
        )
        for s in specs
    ]
    if "gate" in result:
        gate = result["gate"]
        data["gate"] = dict(
            free=gate["free_mib"],
            margin=gate["margin_mib"],
            disk=gate["disk_mib"],
            disk_limit=result["disk_mib"],
        )
    for level in levels:
        name = level["stage"]
        phase = phases.get("empty" if name == "scene" else name, {})
        products = len(level["training_products"])
        require(
            products == len(level["camera_ids"]), "Incorrect training product count"
        )
        data["stages"].append(
            dict(
                stage=name,
                settled=level["device_mib"],
                free=level["free_mib"],
                delta=level.get("delta_mib"),
                peak=phase.get("peak_mib"),
                seconds=phase.get("wall_s"),
                ids=level["camera_ids"],
                products=products,
                usd=len(level["usd_products"]),
                events=sum(level["product_events"].values()),
                viewport_events=level.get("viewport_events"),
                viewport_calls=level.get("viewport_calls"),
                tick=level["tick"],
            )
        )
    for phase in run["phases"]:
        data["phases"].append(
            {k: phase[k] for k in ("stage", "wall_s", "peak_mib", "tail_mib", "n")}
        )
    return data


def write_probe(run, dest):
    output_paths(Path(dest).parent / "diagnosis.json", dest)
    return write_page("diagnosis", payload(run), dest)


def open_report(source):
    """Rebuild from the local measurements, never serve HTML supplied by an episode."""
    path = source / "diagnosis.json"
    require(
        path.is_file()
        and not path.is_symlink()
        and path.resolve().parent == source
        and path.stat().st_size <= 4 * 1024**2,
        "Invalid diagnosis file",
    )
    data = json.loads(path.read_text(encoding="utf-8"))
    reports = source.parent / ".s2h-reports"
    require(
        not reports.is_symlink() and reports.resolve() == reports,
        "Invalid local report directory",
    )
    token = uuid4().hex
    write_probe(data, reports / (token + ".html"))
    return token
