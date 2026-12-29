"""Standalone process entry point. Only standard library imports before SimulationApp."""

import json
import os
from pathlib import Path
import sys
import time
import traceback


def contain_helpers():
    """Bind this standalone worker's children to its lifetime on Windows.

    An unnamed job handle held only by this process closes even if Kit calls
    ExitProcess. Orphan helpers can otherwise keep a recording directory open
    for minutes after a successful exit. Never touch another session's jobs.
    """
    if os.name != "nt" or os.environ.get("S2H_KEEP_CHILDREN") == "1":
        return
    import ctypes as ct
    from ctypes.wintypes import DWORD, HANDLE, BOOL

    size = ct.c_size_t
    large = ct.c_longlong

    class Limits(ct.Structure):
        _fields_ = [
            ("process_time", large),
            ("job_time", large),
            ("limit_flags", DWORD),
            ("working_set_min", size),
            ("working_set_max", size),
            ("active_processes", DWORD),
            ("affinity", size),
            ("priority", DWORD),
            ("scheduling", DWORD),
            ("io_counters", ct.c_ulonglong * 6),
            ("memory_limits_and_peaks", size * 4),
        ]

    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [ct.c_void_p, ct.c_wchar_p]
    kernel.CreateJobObjectW.restype = HANDLE
    kernel.SetInformationJobObject.argtypes = [HANDLE, ct.c_int, ct.c_void_p, DWORD]
    kernel.SetInformationJobObject.restype = BOOL
    kernel.AssignProcessToJobObject.argtypes = [HANDLE, HANDLE]
    kernel.AssignProcessToJobObject.restype = BOOL
    kernel.CloseHandle.argtypes = [HANDLE]
    job = kernel.CreateJobObjectW(None, None)
    limits = Limits(limit_flags=0x2000)  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if (
        not job
        or not kernel.SetInformationJobObject(
            job, 9, ct.byref(limits), ct.sizeof(limits)
        )
        or not kernel.AssignProcessToJobObject(job, HANDLE(-1))
    ):  # current process
        error = ct.get_last_error()
        if job:
            kernel.CloseHandle(job)
        print(
            f"Worker child cleanup unavailable (Windows error {error})", file=sys.stderr
        )
    # On success keep the non-inheritable handle open until process termination.


def run_host(options):
    """Execute only a script explicitly bound by the launcher. The script owns Kit."""
    import hashlib
    import runpy

    path = Path(options["host"]).resolve(strict=True)
    if (
        path.suffix != ".py"
        or hashlib.sha256(path.read_bytes()).hexdigest() != options["host_sha256"]
    ):
        raise ValueError("Host script changed. Review it and restart the launcher.")
    os.environ["S2H_OUTPUT"] = options["out"]
    os.environ["S2H_CAPTURE_ID"] = options["capture_id"]
    os.environ["S2H_GRAPHICS"] = options["graphics"]
    os.environ.pop("S2H_SETUP_PID", None)
    if options.get("setup_only"):
        os.environ["S2H_SETUP_PID"] = str(os.getpid())
    sys.path[:0] = [str(path.parent), str(Path(__file__).resolve().parents[3])]
    if options["parent_abi"] == list(sys.version_info[:2]):
        sys.path.append(options["supplemental_site"])
    os.chdir(path.parent)
    sys.argv = [str(path), *options["args"]]
    try:
        runpy.run_path(str(path), run_name="__main__")
    except SystemExit as exc:
        if exc.code is not None and exc.code != 0:
            raise
    if options.get("setup_only"):
        return dict(ok=True, setup_only=True)
    manifest = Path(options["out"]) / "manifest.json"
    if not manifest.is_file():
        raise ValueError(
            "No recording at S2H_OUTPUT. Call s2h.attach(adapter) in your script."
        )
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    if meta["status"] != "complete":
        raise ValueError("Incomplete recording: " + meta.get("reason", "not closed"))
    return dict(ok=True, samples=meta["samples"], controls=meta["controls"])


def main():
    contain_helpers()
    request = Path(sys.argv[1]).resolve()
    root = request.parent
    options = json.loads(request.read_text(encoding="utf-8"))
    sys.argv = [sys.argv[0]]
    started = time.perf_counter()

    def event(stage, **data):
        with (root / "events.jsonl").open("a", encoding="utf-8") as f:
            print(
                json.dumps(
                    dict(
                        stage=stage,
                        monotonic_ns=time.perf_counter_ns(),
                        elapsed=time.perf_counter() - started,
                        **data,
                    )
                ),
                file=f,
            )

    app = None
    if options["mode"] == "host":
        event("host", pid=os.getpid())
        try:
            result = run_host(options)
            event("drained")
        except BaseException as exc:
            result = dict(ok=False, reason=f"{type(exc).__name__}: {exc}")
            event("failed", reason=result["reason"])
            traceback.print_exc()
        (root / "result.json").write_text(json.dumps(result), encoding="utf-8")
        return 0 if result["ok"] else 1
    try:
        event("startup", pid=os.getpid())
        from isaacsim import SimulationApp

        flags = [
            "--/app/extensions/registryEnabled=false",
            "--/app/vulkan=" + ("false" if options["graphics"] == "d3d12" else "true"),
        ]
        visible = options.get("visible", False)
        if options.get("finish") or options.get("synchronous"):
            flags.extend(
                [
                    "--/app/hydraEngine/waitIdle=true",
                    "--/app/updateOrder/checkForHydraRenderComplete=1000",
                ]
            )
        app = SimulationApp(
            dict(
                headless=not visible,
                renderer="RaytracedLighting"
                if options["mode"] in ("cobot", "cobot_probe")
                else "PathTracing",
                samples_per_pixel_per_frame=8,
                denoiser=True,
                width=640 if visible else 320,
                height=480 if visible else 240,
                multi_gpu=False,
                active_gpu=0,
                physics_gpu=0,
                disable_viewport_updates=not visible,
                anti_aliasing=options.get("aa", 0),
                extra_args=flags,
            )
        )
        event("empty", headless=not visible)
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        if options["parent_abi"] == list(sys.version_info[:2]):
            sys.path.append(options["supplemental_site"])
        import carb.settings

        settings = carb.settings.get_settings()
        settings.set("/omni/replicator/captureOnPlay", False)
        from sim2hand.adapters.isaac.jobs import execute

        data = execute(app, options, event, root)
        result = dict(ok=True, **data)
        event("drained")
    except BaseException as exc:
        result = dict(
            ok=False,
            reason=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
        )
        event("failed", reason=result["reason"])
        traceback.print_exc()
    tmp = root / "result.tmp"
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, root / "result.json")
    if app is not None:
        event("closing")
        app.close()
        (root / "closed").touch()
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
