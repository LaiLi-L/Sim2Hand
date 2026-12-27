"""Paired, sequential Isaac experiment. No simulated performance fallback."""

from __future__ import annotations
import csv
import json
import os
from pathlib import Path
import time
from uuid import uuid4

import numpy as np

from .adapters.isaac.desk import CAMS, VERSION, training_views
from .config import BENCHMARK_TIMEOUT_S, Config
from .doctor import budget, gpu_info
from .episode import metadata
from .render import quality, exclusive, render
from .adapters.isaac.handover import PROFILE as PANDA
from .storage import write_json
from .telemetry import Monitor, phase_costs
from .workflow import collect

SEQUENCES = ("ABCEFD", "DCEFBA", "BADCEF", "CEFDAB")
TARGET_MS = 1000 / 60
TOLERANCE_MS = 1.0


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def directory_size(root):
    return sum(p.stat().st_size for p in Path(root).rglob("*") if p.is_file())


def protocol(repeat, steps, width=320, suite="desk"):
    if not isinstance(repeat, int) or not 1 <= repeat <= 100:
        raise ValueError("Choose 1 to 100 runs")
    if suite not in ("desk", "panda"):
        raise ValueError("Choose the desk or panda suite")
    smoke = 600 if suite == "panda" else 420
    if steps not in (smoke, 3600):
        raise ValueError(
            f"Use {smoke} for a functional smoke test or 3600 for the 60-second protocol"
        )
    scene = PANDA if suite == "panda" else VERSION
    return dict(
        schema="s2h.benchmark.v1",
        repeat=repeat,
        steps=steps,
        sim_seconds=steps / 60,
        scope="correctness smoke"
        if steps == smoke or repeat < 3
        else "60 s paired protocol",
        order=[SEQUENCES[i % len(SEQUENCES)] for i in range(repeat)],
        seeds=[1] * repeat,
        backend="isaac",
        scene=scene,
        physics_hz=120,
        control_hz=60,
        sample_hz=5,
        deadline_ms=TARGET_MS,
        tolerance_ms=TOLERANCE_MS,
        input="script by control ID, no operator",
        cameras=training_views(suite, width),
        quality=quality(scene),
        simulation=(
            f"{steps // 600} dual Panda handovers"
            if suite == "panda"
            else ("9 unassisted transfers" if steps == 3600 else "one transfer")
        ),
        comparison=dict(
            **({"joint_rad": 0.005} if suite == "panda" else {}),
            joint_m=0.001,
            body_m=0.001,
            body_deg=0.5,
            commands="exact",
            contact_events="exact",
        ),
        cache="pre-existing shared driver/Kit cache; new process and empty result cache per stage",
        groups={
            "A": "visible, 60 preview calls/sim s, 3 live",
            "B": "visible, 15 preview calls/sim s, 3 live",
            "C": "visible, 15 preview calls/sim s, no training products",
            "D": "headless, no host preview calls, no training products",
            "E": "state C, one headless process per camera",
            "F": "same state C, one headless process with three cameras",
        },
    )


def controls(jobdir):
    with (Path(jobdir) / "controls.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    starts = np.array([int(r["begin_ns"]) for r in rows], dtype=np.int64)
    intervals = np.diff(starts) * 1e-6
    times = np.array([float(r["write_s"]) for r in rows])
    return dict(
        p50_ms=float(np.median(intervals)),
        p95_ms=float(np.percentile(intervals, 95)),
        p99_ms=float(np.percentile(intervals, 99)),
        deadline_miss_fraction=float(np.mean(intervals > TARGET_MS + TOLERANCE_MS)),
        measured_intervals=len(intervals),
        record_hook_plus_encode_s=float(sum(times)),
        input_latency_ms=None,
    )


def capture_metrics(source, run):
    result = run["result"]
    meta = metadata(source, verify=False)
    calc = controls(run["jobdir"])
    counts = result["product_events"]
    elapsed = result["wall_s"]
    return dict(
        **calc,
        writer=meta["writer"],
        missed=sum(s["missed"] for s in meta["segments"]),
        missing_ticks=sum(s["missing_ticks"] for s in meta["segments"]),
        viewport_events=sum(
            n for p, n in counts.items() if p not in result["training_products"]
        ),
        training_events=sum(
            n for p, n in counts.items() if p in result["training_products"]
        ),
        product_events=counts,
        training_products=len(result["training_products"]),
        viewport_calls=result["preview_frames"],
        preview_calls_per_wall_s=result["preview_frames"] / elapsed,
        steps_per_s=result["physical_steps"] / elapsed,
        capture_rtf=result["rtf"],
        capture_s=elapsed,
        physical_steps=result["physical_steps"],
        sim_s=result["sim_s"],
        samples=result["samples"],
        transfers=result.get("transfers"),
        success=result["success"],
        contacts=result["contacts"],
        capture_process_s=run["duration_s"],
    )


def wait_for_idle():
    # A just-closed Kit process can still affect the one-second utilisation window.
    # The preflight in launch() always rechecks clients, memory and disk.
    for _ in range(8):
        cards, _ = gpu_info()
        if not cards or cards[0]["utilization"] <= 15:
            return
        time.sleep(0.5)


def _perform(folder, group, steps, seed, source, runtime, width, suite):
    runs = []
    values = {}
    if group in "ABCD":
        live = group in "AB"
        cfg = Config(
            preset="minimal" if group == "D" else "low-vram",
            preview_fps=60 if group == "A" else 15,
            cameras=dict.fromkeys(CAMS, "live") if live else None,
        )
        run = collect(
            folder / "state",
            config=cfg,
            steps=steps,
            width=width,
            variant=suite,
            fixed_preview=True,
            shuttle=steps == 3600 and suite == "desk",
            seed=seed,
            **runtime,
        )
        runs.append(run)
        if metadata(folder / "state", verify=False)["scene"][
            "cameras"
        ] != training_views(suite, width):
            raise ValueError("Recorded cameras differ from the benchmark protocol")
        values = capture_metrics(folder / "state", run)
        if (
            values["training_products"] != (3 if live else 0)
            or values["missed"]
            or values["missing_ticks"]
        ):
            raise ValueError(
                "Product count or sampling completeness differs from the protocol"
            )
        if not values["success"]:
            raise ValueError("Incomplete transfer: see capture.json and controls.csv")
        source = folder / "state"
    if group in "ABEF":
        job = render(
            source,
            folder / "rgb",
            serial=group != "F",
            online=group in "AB",
            force=True,
            **runtime,
        )
        workers = [r["worker"] for r in job["stages"] if "worker" in r]
        expected = {"A": 0, "B": 0, "E": 3, "F": 1}[group]
        if len(workers) != expected or job["decoded"] != 3 * (steps // 12):
            raise ValueError("Unexpected worker count or number of verified RGB frames")
        for worker in workers:
            if len(worker["result"]["training_products"]) != (1 if group == "E" else 3):
                raise ValueError("Incorrect render product allocation")
        runs += workers
        values.update(
            decoded=job["decoded"],
            merge_s=job["merge_s"],
            render_id=job["render_id"],
            worker_render_s=[r["result"]["render_s"] for r in workers],
            worker_wall_s=[r["duration_s"] for r in workers],
            source_sha256=metadata(source, verify=False)["trajectory_sha256"],
        )
    return values, runs


def _run(folder, group, steps, seed, source, runtime, gpu, width, suite):
    folder.mkdir(parents=True)
    monitor = Monitor(
        folder / "telemetry.csv", gpu["uuid"], runtime.get("interval", 0.075)
    )
    start = time.perf_counter_ns()
    info = dict(group=group, seed=seed, status="incomplete", start_ns=start)
    write_json(folder / "attempt.json", info)
    try:
        with monitor:
            values, runs = _perform(
                folder, group, steps, seed, source, runtime, width, suite
            )
        info.update(values)
        info["workers"] = [
            dict(
                jobdir=Path(r["jobdir"]).relative_to(folder).as_posix(),
                duration_s=r["duration_s"],
                start_ns=r["start_ns"],
                device_peak_mib=r["device_peak_mib"],
                phases=phase_costs(r["jobdir"]),
            )
            for r in runs
        ]
        info["status"] = "complete"
    except BaseException as exc:
        info["reason"] = str(exc)
        info["status"] = "budget_stop" if "Budget stop" in str(exc) else "failed"
        raise
    finally:
        elapsed = (time.perf_counter_ns() - start) / 1e9
        info.update(
            wall_s=elapsed, disk_bytes=directory_size(folder), **monitor.summary()
        )
        if info.get("decoded"):
            info.update(
                images_per_wall_s=info["decoded"] / elapsed,
                sets_per_wall_s=info["decoded"] / 3 / elapsed,
            )
        write_json(folder / "attempt.json", info)
    return info


def _fingerprint(info, graphics):
    gpu = info["gpu"][0]
    return dict(
        gpu_uuid=gpu["uuid"],
        card=gpu["name"],
        driver=gpu["driver"],
        total_mib=gpu["total_mib"],
        graphics=graphics
        or os.getenv("S2H_GRAPHICS")
        or ("d3d12" if os.name == "nt" else "vulkan"),
        os=info["os"],
        python=info["python"],
        isaac=info["isaac_version"],
    )


def archive_partial_chain(trial):
    """Preserve a stopped attempt before restarting the continuous C→E timer.

    Call under the suite lock. A standalone render may reuse a finished camera.
    An end-to-end cost needs a new capture and a new render in one observation.
    """
    if (trial / "C-E.json").exists() or not (trial / "C-E-telemetry.csv").is_file():
        return None
    members = [trial / name for name in ("C", "E", "F", "C-E-telemetry.csv")]
    if trial.resolve() != trial or any(
        p.resolve() != p or p.is_symlink() for p in members
    ):
        raise ValueError("Expected ordinary paths inside the benchmark directory")
    for path in members[:-1]:
        if path.exists() and (
            not (path / "attempt.json").is_file()
            or read(path / "attempt.json").get("group") != path.name
        ):
            raise ValueError("Cannot identify partial benchmark data")
    previous = trial / ("partial-chain-" + uuid4().hex[:8])
    previous.mkdir()
    for path in members:
        if path.exists():
            path.rename(previous / path.name)
    return previous


def benchmark(
    out, *, repeat=3, steps=3600, width=320, suite="desk", progress=print, **runtime
):
    """Run in a foreground process. Resume a stopped suite without overwriting a failed attempt."""
    root = Path(out).resolve()
    recipe = protocol(repeat, steps, width, suite)
    runtime.setdefault("timeout", BENCHMARK_TIMEOUT_S)
    with exclusive(root):
        info = budget(
            root,
            runtime.get("python"),
            reserve_mib=runtime.get("reserve", 1200),
            disk_mib=runtime.get("disk", 1024),
            allow_clients=os.getenv("S2H_IDLE_DESKTOP_CLIENTS", "").split(","),
        )
        recipe["machine"] = _fingerprint(info, runtime.get("graphics"))
        if suite == "panda":
            from .adapters.isaac.panda_model import fingerprint, locate

            recipe["asset"] = fingerprint(locate(info["isaac_python"]))
        config = root / "protocol.json"
        if config.exists():
            if read(config) != recipe:
                raise ValueError(
                    "Configuration changed. Select a new benchmark output directory."
                )
        else:
            write_json(config, recipe)
            write_json(root / "environment.json", info)
        gpu = info["gpu"][0]
        for i, (order, seed) in enumerate(zip(recipe["order"], recipe["seeds"]), 1):
            trial = root / f"pair-{i:02d}"
            trial.mkdir(exist_ok=True)
            if archive_partial_chain(trial):
                progress(f"{i}/{repeat} restarting C and E for continuous timing")
            chain = None
            for group in order:
                folder = trial / group
                if (folder / "attempt.json").exists() and read(folder / "attempt.json")[
                    "status"
                ] == "complete":
                    continue
                if folder.exists():
                    folder.rename(trial / (group + "-incomplete-" + uuid4().hex[:8]))
                progress(f"{i}/{repeat} {group}  {recipe['groups'][group]}")
                wait_for_idle()
                if group == "C":
                    chain = Monitor(
                        trial / "C-E-telemetry.csv",
                        gpu["uuid"],
                        runtime.get("interval", 0.075),
                    )
                    chain.__enter__()
                    begin = time.perf_counter_ns()
                try:
                    result = _run(
                        folder,
                        group,
                        steps,
                        seed,
                        trial / "C" / "state",
                        runtime,
                        gpu,
                        width,
                        suite,
                    )
                    progress(
                        f"{i}/{repeat} {group}  {result['wall_s']:.2f} s  {result['device_peak_mib']} MiB"
                    )
                except BaseException:
                    if chain is not None:
                        chain.__exit__(None, None, None)
                    raise
                if group == "E" and chain is not None:
                    chain.__exit__(None, None, None)
                    write_json(
                        trial / "C-E.json",
                        dict(
                            start_ns=begin,
                            wall_s=(time.perf_counter_ns() - begin) / 1e9,
                            status="complete",
                            **chain.summary(),
                        ),
                    )
                    chain = None
            if chain is not None:
                chain.__exit__(None, None, None)
    return root
