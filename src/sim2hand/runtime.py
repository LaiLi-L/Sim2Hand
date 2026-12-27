"""An isolated Kit child per job, with a durable request, timeline, and result."""

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import time
import uuid

from .doctor import budget, check_batch_paths
from .storage import write_json
from .telemetry import Monitor


def _environment():
    env = os.environ.copy()
    for key in ("PYTHONHOME", "PYTHONEXE", "PYTHONPATH", "VIRTUAL_ENV", "CONDA_PREFIX"):
        env.pop(key, None)
    env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    if os.name == "nt":
        env["PATH"] = os.pathsep.join(
            p for p in env["PATH"].split(os.pathsep) if "windowsapps" not in p.lower()
        )
    return env


def _command(exe, script, request):
    # No user-supplied options on the batch command line. Values travel in JSON.
    check_batch_paths(exe, script, request)
    return [str(exe), str(script), str(request)]


def preflight_only(out, *, _claim=None):
    """Allow an exact retry only when no worker ever entered this output."""
    out = Path(out)
    logs, live = out / "logs", out / "live"
    try:
        if not logs.is_dir() or logs.resolve() != logs.absolute():
            return False
        if any(p not in (logs, live, _claim) for p in out.iterdir()):
            return False
        if live.is_symlink() or (
            live.exists() and (live.resolve() != live.absolute() or any(live.iterdir()))
        ):
            return False
        found = False
        for folder in logs.iterdir():
            path = folder / "run.json"
            if (
                path.resolve() != path.absolute()
                or not path.is_file()
                or path.stat().st_size > 16384
                or any(p != path for p in folder.iterdir())
            ):
                return False
            receipt = json.loads(path.read_bytes())
            if receipt["stage"] != "preflight" or receipt["ok"] is not False:
                return False
            found = True
        return found
    except (KeyError, TypeError, OSError, ValueError, RuntimeError):
        return False


def _host_exception(log):
    """An exception can reach Kit's stderr before app.close() exits the interpreter."""
    marker = "[py stderr]: Traceback (most recent call last):"
    if marker not in log:
        return None
    message = None
    for line in log.rsplit(marker, 1)[1].splitlines():
        if "[py stderr]: " not in line:
            continue
        detail = line.split("[py stderr]: ", 1)[1]
        if detail and not detail[0].isspace() and ": " in detail:
            message = detail[:1000]
    return message


def _host_receipt(job):
    """Kit can exit the interpreter inside app.close(). Accept only this launch's committed data."""
    from .episode import metadata

    if job.get("setup_only"):
        from .adapters.isaac.setup import read_setup

        read_setup(job["out"], job["capture_id"])
        return dict(ok=True, setup_only=True)
    meta = metadata(job["out"])
    if (
        meta.get("capture_id") != job["capture_id"]
        or meta["scene"]["backend"] != "isaac"
    ):
        raise ValueError(
            "No matching Isaac recording. Use s2h.attach(adapter) with the launcher output."
        )
    expected = meta["scene"].get("recorded_live")
    if expected:
        from .render import live_registry
        from .storage import digest

        folder = Path(job["out"]) / "live"
        data = live_registry(job["out"], meta)
        for name in expected:
            file = folder / (name + ".hdf5")
            if (
                file.resolve() != file.absolute()
                or digest(file) != data["streams"][name]["sha256"]
            ):
                raise ValueError("Missing or changed live camera " + name)
    return dict(
        ok=True,
        samples=meta["samples"],
        controls=meta["controls"],
        receipt="committed_episode",
    )


def launch(
    job,
    directory,
    *,
    python=None,
    timeout=600,
    reserve=1200,
    disk=1024,
    graphics=None,
    interval=0.075,
):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    jobdir = directory / (job["mode"] + "-" + uuid.uuid4().hex[:10])
    jobdir.mkdir()
    allow = tuple(filter(None, os.getenv("S2H_IDLE_DESKTOP_CLIENTS", "").split(",")))
    request = jobdir / "request.json"
    script = Path(__file__).resolve().parent / "adapters" / "isaac" / "worker.py"
    try:
        if (
            not math.isfinite(timeout)
            or timeout <= 0
            or not math.isfinite(interval)
            or interval <= 0
        ):
            raise ValueError("Use positive finite worker timeout and sampling interval")
        graphics = (
            graphics
            or os.getenv("S2H_GRAPHICS")
            or ("d3d12" if os.name == "nt" else "vulkan")
        )
        if graphics not in ("d3d12", "vulkan") or (
            graphics == "d3d12" and os.name != "nt"
        ):
            raise ValueError("Choose vulkan, or d3d12 on Windows")
        info = budget(
            directory, python, reserve_mib=reserve, disk_mib=disk, allow_clients=allow
        )
        cmd = _command(info["isaac_python"], script, request)
    except (RuntimeError, ValueError) as exc:
        write_json(
            jobdir / "run.json", dict(ok=False, stage="preflight", reason=str(exc))
        )
        raise
    gpu = info["gpu"][0]
    write_json(
        request,
        dict(
            job,
            graphics=graphics,
            supplemental_site=sysconfig.get_path("purelib"),
            parent_abi=list(sys.version_info[:2]),
            gpu_uuid=gpu["uuid"],
            version=info["isaac_version"],
            reserve_mib=reserve,
            disk_mib=disk,
        ),
    )
    write_json(jobdir / "environment.json", info)
    started = time.perf_counter()
    start_ns = time.perf_counter_ns()
    monitor = Monitor(jobdir / "telemetry.csv", gpu["uuid"], interval)
    result = None
    failure = None
    rc = None
    log = jobdir / "kit.log"
    with monitor, log.open("wb") as out:
        try:
            p = subprocess.Popen(
                cmd,
                cwd=jobdir,
                env=_environment(),
                stdout=out,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                start_new_session=(os.name != "nt"),
            )
            try:
                rc = p.wait(timeout=timeout)
            except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/PID", str(p.pid), "/T", "/F"],
                        capture_output=True,
                        timeout=20,
                    )
                else:
                    import signal

                    os.killpg(p.pid, signal.SIGTERM)
                p.wait(timeout=20)
                raise RuntimeError("Kit worker interrupted or timed out") from exc
        except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
            failure = str(exc)
    text = log.read_text(encoding="utf-8", errors="replace")
    stage = "before_kit"
    events = jobdir / "events.jsonl"
    if events.exists():
        for line in events.read_text(encoding="utf-8").splitlines():
            try:
                stage = json.loads(line)["stage"]
            except (KeyError, ValueError):
                pass
    reply = jobdir / "result.json"
    if reply.is_file():
        result = json.loads(reply.read_text(encoding="utf-8"))
        if not result.get("ok"):
            failure = result.get("reason", "Worker failed")
    if job["mode"] == "host" and rc == 0 and failure is None:
        try:
            if not result and (error := _host_exception(text)):
                raise ValueError(error)
            result = _host_receipt(job)
            write_json(reply, result)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            action = (
                "initialize the portable scene"
                if job.get("setup_only")
                else "finish the recording"
            )
            hint = (
                " Use s2h.attach(adapter) with the launcher output."
                if isinstance(exc, FileNotFoundError)
                else ""
            )
            failure = f"Host did not {action}. {exc}{hint}"
            result = None
    if (
        "[Fatal]" in text
        or "Windows fatal exception" in text
        or "Segmentation fault" in text
    ):
        failure = f"Native Kit crash at {stage}" + (
            ". Try --graphics d3d12 on Windows."
            if graphics == "vulkan" and os.name == "nt"
            else ""
        )
    elif rc or not result:
        failure = failure or f"Missing success marker or worker exit {rc} at {stage}"
    elif (
        "Simulation App Shutting Down" not in text and not (jobdir / "closed").is_file()
    ):
        failure = failure or "Kit shutdown unconfirmed"
    summary = dict(
        ok=failure is None,
        reason=failure,
        exit_code=rc,
        stage=stage,
        duration_s=time.perf_counter() - started,
        start_ns=start_ns,
        graphics=graphics,
        **monitor.summary(),
    )
    write_json(jobdir / "run.json", summary)
    if failure:
        raise RuntimeError(f"{failure} · {jobdir}")
    return dict(summary, jobdir=str(jobdir), result=result)
