"""Measure a chosen Isaac scene with a budget check before each increase."""

from contextlib import ExitStack
import ctypes as ct
import os
import shutil
import time


from ...telemetry import Memory, check
from .vision import CameraGroup, FrameMeter, encode


def _viewport_product():
    from omni.kit.viewport.utility import get_active_viewport

    view = get_active_viewport()
    return str(view.render_product_path) if view and view.render_product_path else None


def _warm_viewport(world, meter):
    """Wait for the active viewport itself before charging the first camera."""
    tick = world.current_time_step_index
    started = time.monotonic()
    deadline = started + 45
    previous = 0
    for calls in range(1, 241):
        world.render()
        if world.current_time_step_index != tick:
            raise RuntimeError("Preview warm-up advanced physics")
        product = _viewport_product()
        count = meter.counts.get(product, 0) if product else 0
        if calls >= 18 and count >= 5:
            return dict(
                viewport_product=product, viewport_calls=calls, viewport_events=count
            )
        remaining = deadline - time.monotonic()
        if remaining <= 0 or calls == 240:
            break
        # Cold Kit can consume the entire call budget in two seconds with no
        # frames. Yield only when the active product has stopped making progress.
        if calls >= 30 and count == previous:
            time.sleep(min(0.15, remaining))
            if time.monotonic() >= deadline:
                break
        previous = count
    raise RuntimeError(
        f"Insufficient preview frames for {product!r} "
        f"({count} in {calls} calls over {time.monotonic() - started:.1f} s). "
        "Keep the Kit viewport visible and retry the probe."
    )


def diagnose(app, host, job, event, root):
    from .jobs import _info, _render_products, _sample
    from ...pressure import window
    from ...config import Config
    from ...render import validate_spec

    scene = host.describe()
    specs = scene["cameras"] if job.get("restorer") else job["specs"]
    if not specs:
        raise ValueError("A probe needs at least one declared training camera")
    plan = Config(**job.get("capture_config", {})).resolve(specs)
    for spec in specs:
        validate_spec(spec, scene)
    info = dict(
        scene=scene["profile"],
        specs=specs,
        plan=plan["cameras"],
        reserve_mib=job["reserve_mib"],
        disk_mib=job["disk_mib"],
    )

    levels = []
    with ExitStack() as stack:
        lib = ct.CDLL("nvml.dll" if os.name == "nt" else "libnvidia-ml.so.1")
        check(lib.nvmlInit_v2())
        stack.callback(lib.nvmlShutdown)
        device = ct.c_void_p()
        check(
            lib.nvmlDeviceGetHandleByUUID(
                job["gpu_uuid"].encode("ascii"), ct.byref(device)
            )
        )
        meter = FrameMeter()
        stack.callback(meter.close)
        if job.get("source"):
            import h5py
            from pathlib import Path

            with h5py.File(Path(job["source"]) / "trajectory.hdf5", "r") as f:
                state = _sample(f, 0)
                info["sample_id"] = int(f["samples/sample_id"][0])
            host.restore(state)
        else:
            state = host.snapshot()
        cams = None

        def reading():
            mem = Memory()
            check(lib.nvmlDeviceGetMemoryInfo(device, ct.byref(mem)))
            return dict(
                device_mib=mem.used / 2**20,
                free_mib=mem.free / 2**20,
                disk_mib=shutil.disk_usage(root).free // 2**20,
            )

        def finish(name, **extra):
            data = dict(stage=name, **reading(), **_info(host, cams), **extra)
            data.update(product_events=dict(meter.counts))
            levels.append(data)
            event("settled", level=data)
            meter.counts.clear()

        def gate(name, margin=0):
            now = reading()
            if (
                now["free_mib"] < job["reserve_mib"] + margin
                or now["disk_mib"] < job["disk_mib"]
            ):
                info["gate"] = dict(next_stage=name, margin_mib=margin, **now)
                event("budget_stop", **info["gate"])
                return False
            event(name, **now)
            return True

        def stopped(name):
            return dict(
                levels=levels,
                status="budget_stop",
                stopped_before=name,
                oom_observed=False,
                **info,
            )

        finish("scene")
        if not gate("preview"):
            return stopped("preview")
        finish(
            "preview",
            viewport_requested=[640, 480],
            **_warm_viewport(host.world, meter),
        )
        # The previous observed addition is a gate for the next one, not a capacity prediction.
        margin = 0.0
        for n, spec in enumerate(specs, 1):
            name = {1: "one", 2: "two", 3: "three"}.get(n, f"camera_{n}")
            if not gate(name, margin):
                return stopped(name)
            if cams is None:
                cams = CameraGroup(host, [spec])
                stack.callback(cams.close)
            else:
                cams.add([spec])
            app.reset_render_settings()
            cams.warm(state, 3)
            finish(name, specs=specs[:n])
            margin = max(0.0, levels[-1]["device_mib"] - levels[-2]["device_mib"])
        if not gate("encode"):
            return stopped("encode")
        intervals = []
        watch = []
        count = job.get("watch_frames", 24)
        nbytes = 0
        for k in range(count):
            start = time.perf_counter()
            images = cams.read(state)
            read = time.perf_counter() - start
            encoding = writing = 0.0
            for name, image in images.items():
                t = time.perf_counter()
                jpeg = encode(image["rgb"])
                encoding += time.perf_counter() - t
                t = time.perf_counter()
                nbytes += (root / (name + ".jpg")).write_bytes(jpeg.tobytes())
                writing += time.perf_counter() - t
            del images, image, jpeg
            intervals.append(encoding + writing)
            now = reading()
            watch.append(
                dict(
                    device_mib=now["device_mib"],
                    products=len(_render_products(host)),
                    read_ms=1000 * read,
                    write_ms=1000 * (encoding + writing),
                    encode_ms=1000 * encoding,
                    io_ms=1000 * writing,
                )
            )
            if k % 16 == 15:
                event("encode", completed=k + 1, total=count)
            if (
                now["free_mib"] < job["reserve_mib"]
                or now["disk_mib"] < job["disk_mib"]
            ):
                info["gate"] = dict(next_stage="encode", margin_mib=0, **now)
                event("budget_stop", **info["gate"])
                break
        info["pressure"] = window(watch, job.get("target_hz", 5))
        finish("encode", bytes=nbytes, write_s=intervals, observations=watch)
        if "gate" in info:
            return stopped("encode")
        return dict(levels=levels, status="complete", oom_observed=False, **info)
