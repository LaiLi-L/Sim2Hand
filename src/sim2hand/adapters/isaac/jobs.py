"""Host-owned standalone example. Only imported inside an initialized Kit process."""

from contextlib import ExitStack
import csv
from pathlib import Path
import time

import h5py
import numpy as np

from ...config import Config
from ...session import attach
from ...shard import Shards
from .desk import Desk, GOAL, CUBE, scripted
from .vision import CameraGroup, FrameMeter


def _sample(f, k):
    return {
        key: f["samples/" + key][k]
        for key in ("q", "root", "other_roots", "objects", "mounts")
        if key in f["samples"]
    }


def _render_products(host):
    from pxr import UsdRender

    return [str(p.GetPath()) for p in host.stage.Traverse() if p.IsA(UsdRender.Product)]


def _info(host, group):
    return dict(
        training_products=list(group.products) if group else [],
        usd_products=_render_products(host),
        camera_ids=list(group.devices) if group else [],
        tick=int(host.world.current_time_step_index),
    )


def _cameras(app, host, job, event, specs, state, stack):
    if not specs:
        return None
    event("allocate", cameras=specs)
    cams = CameraGroup(host, specs, subframes=job.get("subframes", 2))
    stack.callback(cams.close)
    app.reset_render_settings()
    if job.get("synchronous"):
        import carb.settings

        settings = carb.settings.get_settings()
        synchronous = (
            bool(settings.get("/app/hydraEngine/waitIdle"))
            and settings.get("/app/updateOrder/checkForHydraRenderComplete") == 1000
            and settings.get("/rtx/pathtracing/spp") == 8
        )
    event("warmup", **_info(host, cams))
    cams.warm(state, job.get("warmup", 3))
    if job.get("synchronous") and synchronous:
        old = settings.get("/omni/replicator/captureOnPlay")
        stack.callback(settings.set, "/omni/replicator/captureOnPlay", old)
        settings.set("/omni/replicator/captureOnPlay", True)
        cams.synchronous = True
    event("ready", **_info(host, cams))
    return cams


def _render_pass(host, group, job, event, states, indices, n):
    """Read a bounded amount of state. A pass owns its files until all frames close."""
    specs = group.specs
    names = list(group.devices)
    start = time.perf_counter()
    event("render", **_info(host, group))
    with Shards(job, specs) as shards:
        for k in range(n):
            if k % 32 == 0:
                event("render", sample=k, total=n, camera_ids=names)
            state = {key: column[k] for key, column in states.items()}
            try:
                host.restore(state)
                images = group.read(state)
                shards.append(*(int(column[k]) for column in indices), images)
                if job.get("test_stop_after") == k + 1 and (
                    "test_stop_camera" not in job or job["test_stop_camera"] in names
                ):
                    raise InterruptedError(
                        "Recovery test stopped a partially written camera"
                    )
            except Exception as exc:
                raise RuntimeError(f"camera {names}, sample {k}: {exc}") from exc
        event("flush", camera_ids=names)
    return time.perf_counter() - start


def render(app, host, job, event):
    specs = job["specs"]
    reuse = job.get("reuse", False)
    with ExitStack() as stack:
        f = stack.enter_context(h5py.File(Path(job["source"]) / "trajectory.hdf5", "r"))
        state = _sample(f, 0)
        samples = f["samples"]
        states = {key: samples[key] for key in state}
        indices = [samples[key] for key in ("sample_id", "segment", "control_id")]
        n = len(indices[0])
        host.restore(state)
        group = _cameras(
            app, host, job, event, specs[:1] if reuse else specs, state, stack
        )
        meter = FrameMeter()
        stack.callback(meter.close)
        products = _render_products(host)
        passes = []
        for i in range(len(specs) if reuse else 1):
            if i:
                host.restore(state)
                group.retarget(specs[i])
                event("warmup", **_info(host, group))
                group.warm(state, job.get("warmup", 3))
                event("ready", **_info(host, group))
            if reuse and (
                len(group.products) != 1 or _render_products(host) != products
            ):
                raise RuntimeError(
                    "The render product set changed during sequential rendering"
                )
            duration = _render_pass(host, group, job, event, states, indices, n)
            passes.append(dict(render_s=duration, **_info(host, group)))
            if reuse:
                # The parent may recover this closed view if a later camera fails.
                # Never treat a partially flushed file as a completed checkpoint.
                name = specs[i]["id"]
                pending = Path(job["shards"][name])
                pending.replace(pending.with_suffix(".ready"))
                event(
                    "checkpoint", camera_ids=[name], completed=i + 1, total=len(specs)
                )
        return dict(
            samples=n,
            render_s=sum(p["render_s"] for p in passes),
            synchronous=getattr(group, "synchronous", False),
            product_events=dict(meter.counts),
            passes=passes,
            **_info(host, group),
        )


def _assert_cycle(host, prev):
    if host.stamp().physics_step - prev.physics_step != 2:
        raise RuntimeError("A host control must contain exactly two physics steps")


def capture(app, host, job, event, root):
    config = Config(**job["config"])
    specs = job.get("specs", [])
    visible = job.get("visible", False)
    preview_fps = config.preview_fps if visible else 0
    if visible:
        from isaacsim.core.utils.viewports import set_camera_view

        eye, target = getattr(host, "viewport", ([0.0, -1.18, 0.83], [0.0, 0.0, 0.1]))
        set_camera_view(eye=np.array(eye), target=np.array(target))
    with ExitStack() as stack:
        group = _cameras(app, host, job, event, specs, host.snapshot(), stack)
        meter = FrameMeter()
        stack.callback(meter.close)
        recorder = None
        if job.get("save_preview"):
            from .preview import ViewportRecorder

            recorder = ViewportRecorder(host, meter, job["out"])
            stack.callback(recorder.close)
            event("viewport", product=recorder.product)
            for _ in range(3):
                recorder.read(host.snapshot())
        if group:
            shards = stack.enter_context(Shards(job, specs))
        attached = not job.get("bare")
        controls = None
        if job.get("keyboard") or job.get("intents"):
            from .controls import Inputs

            controls = Inputs(app, host, job, stack)
        rec = (
            stack.enter_context(attach(host, output=job["out"], config=config))
            if attached
            else None
        )
        if rec is not None and group:
            rec.desc["recorded_live"] = [s["id"] for s in specs]
        steps = job["steps"]
        metrics = stack.enter_context(
            (root / "controls.csv").open("w", newline="", encoding="utf-8")
        )
        writer = csv.writer(metrics)
        writer.writerow(
            [
                "control_id",
                "begin_ns",
                "submitted_ns",
                "end_ns",
                "physics_step",
                "sim_time",
                "preview",
                "sample_id",
                "write_s",
            ]
        )
        initial = host.stamp()
        start = time.perf_counter()
        trace = []
        previews = 0
        preview_due = start
        event("capture", **_info(host, group))
        for k in range(steps):
            if visible and not app.is_running():
                raise InterruptedError("Operator closed the viewport")
            t0 = time.perf_counter_ns()
            prev = host.stamp()
            obs = host.q()
            seq = -1
            if controls:
                incoming = controls.read()
                if incoming is None:
                    break
                action, seq = incoming
            elif hasattr(host, "command"):
                action = host.command(k, host.diagnostic)
            else:
                action = scripted(k, host.diagnostic, job.get("shuttle", False))
            if attached:
                rec.before_step(obs, action, control_id=k, input_seq=seq)
            host.apply(action)
            submitted = time.perf_counter_ns()
            host.step()
            write_start = time.perf_counter()
            sample_id = rec.after_step(control_id=k) if attached else None
            write_s = time.perf_counter() - write_start
            actual = host.snapshot()
            if group and sample_id is not None:
                images = group.read(actual)
                enc = time.perf_counter()
                shards.append(sample_id, 0, k, images)
                write_s += time.perf_counter() - enc
            if recorder and sample_id is not None:
                recorder.read(actual, sample_id, k)
            preview = False
            if preview_fps:
                if job.get("fixed_preview"):
                    preview = int((k + 1) * preview_fps / 60) > int(
                        k * preview_fps / 60
                    )
                else:
                    preview = time.perf_counter() >= preview_due
                if preview:
                    host.world.render()
                    previews += 1
                    preview_due = time.perf_counter() + 1 / preview_fps
            _assert_cycle(host, prev)
            stamp = host.stamp()
            trace.append(
                np.r_[
                    action,
                    actual["q"],
                    actual["objects"][: len(host.parts)].ravel(),
                    actual["events"],
                ]
            )
            writer.writerow(
                [
                    k,
                    t0,
                    submitted,
                    time.perf_counter_ns(),
                    stamp.physics_step,
                    stamp.sim_time,
                    int(preview),
                    sample_id if sample_id is not None else -1,
                    write_s,
                ]
            )
            if k % 120 == 119:
                event("capture", completed=k + 1, total=steps)
        elapsed = time.perf_counter() - start
        final = host.stamp()
        event("flush")
        if not trace:
            raise ValueError("Empty recording")
        steps = len(trace)
        data = np.stack(trace)
        np.save(root / "trace.npy", data)
        stats = dict(
            controls=steps,
            physical_steps=final.physics_step - initial.physics_step,
            sim_s=final.sim_time - initial.sim_time,
            wall_s=elapsed,
            rtf=(final.sim_time - initial.sim_time) / elapsed,
            preview_frames=previews,
            samples=rec.samples if rec else 0,
            renderer_frames=dict(group.frames) if group else {},
            product_events=dict(meter.counts),
            **_info(host, group),
        )
        if host.variant == "panda":
            from .handover import evaluate

            if not attached:
                # A run without attach() produces no episode manifest.
                stats["bare_scene"] = host.describe()
            stats.update(evaluate(data))
            return stats
        center = data[:, 20:23]
        events = data[:, 27:]
        stats.update(
            peak_height_m=float(center[:, 2].max()),
            end_xyz=center[-1].tolist(),
            goal_offset_m=float(np.linalg.norm(center[-1, :2] - GOAL)),
            contacts=events.sum(axis=0).astype(int).tolist(),
            released=bool(
                events[:, :2].all(axis=1).any()
                and not events[-1, :2].any()
                and events[-1, 2]
            ),
        )
        stats["success"] = bool(
            not host.diagnostic
            and stats["released"]
            and stats["goal_offset_m"] < 0.019
            and stats["peak_height_m"] > 0.11
            and np.max(np.ptp(center[-15:], axis=0)) < 0.001
        )
        if job.get("shuttle"):
            stats["transfers"] = []
            for j in range(steps // 400):
                seg = center[400 * j : 400 * (j + 1)]
                touch = events[400 * j : 400 * (j + 1)]
                goal = CUBE[:2] if j % 2 else GOAL
                dist = float(np.linalg.norm(seg[-1, :2] - goal))
                release = bool(
                    touch[:, :2].all(axis=1).any()
                    and not touch[-1, :2].any()
                    and touch[-1, 2]
                )
                success = bool(
                    release
                    and seg[:, 2].max() > 0.11
                    and dist < 0.019
                    and np.max(np.ptp(seg[-15:], axis=0)) < 0.001
                )
                stats["transfers"].append(
                    dict(
                        released=release,
                        offset_m=dist,
                        peak_height_m=float(seg[:, 2].max()),
                        success=success,
                    )
                )
            stats["success"] = bool(
                stats["transfers"] and all(x["success"] for x in stats["transfers"])
            )
        return stats


def execute(app, job, event, root):
    if job.get("setup") and job["mode"] == "probe":
        from .setup import load_setup
        from .probe import diagnose

        host = load_setup(app, job)
        return diagnose(app, host, job, event, root)
    if job.get("portable") and job["mode"] in ("render", "probe"):
        from .portable import load_portable
        from ...episode import metadata
        from ...render import identity

        meta = metadata(job["source"])
        if identity(meta) != job["portable"]:
            raise ValueError("Scene or episode changed after preflight")
        host = load_portable(app, job["source"], meta["scene"])
        if job["mode"] == "probe":
            from .probe import diagnose

            return diagnose(app, host, job, event, root)
        event("scene", **_info(host, None))
        return render(app, host, job, event)
    if job["mode"] == "probe" and job.get("restorer"):
        from .rigid import load_factory
        from .probe import diagnose

        if job.get("source"):
            from .rigid import load_scene
            from ...episode import metadata

            host = load_scene(app, metadata(job["source"])["scene"], job["restorer"])
        else:
            host = load_factory(app, job["restorer"], job["restorer_sha256"])
        return diagnose(app, host, job, event, root)
    if job["mode"] == "render" and job.get("restorer"):
        from .rigid import load_scene
        from ...episode import metadata

        host = load_scene(app, metadata(job["source"])["scene"], job["restorer"])
        event("scene", **_info(host, None))
        return render(app, host, job, event)
    if job["mode"] == "cobot_probe":
        from .cobot import phase_probe

        return phase_probe(app, job, event, root)
    if job["mode"] == "cobot":
        from .cobot import restore_native

        return restore_native(app, job, event, root)
    kwargs = dict(
        diagnostic=job.get("diagnostic", False),
        seed=job.get("seed", 1),
        camera_width=job.get("camera_width", 320),
    )
    if job.get("variant") == "panda":
        from .panda import PandaDesk

        host = PandaDesk(**kwargs)
    else:
        host = Desk(job.get("variant", "desk"), **kwargs)
    host.version = job.get("version") or "unknown"
    if job["mode"] == "probe":
        from .probe import diagnose

        return diagnose(app, host, job, event, root)
    if job["mode"] in ("render", "action"):
        from ...episode import metadata

        scene = metadata(job["source"])["scene"]
        actual = host.describe()
        for key in (
            "profile",
            "objects",
            "mounts",
            "joints",
            "physics_dt",
            "frame",
            "asset",
            "controller",
            "action_names",
            "units",
            "event_names",
            "variant",
        ):
            if scene[key] != actual[key]:
                raise ValueError(f"Cannot restore changed {key} registry")
    event("scene", **_info(host, None))
    if job["mode"] == "action":
        from ...replay import run_actions

        return run_actions(host, job["source"], root, event)
    if job["mode"] == "render":
        return render(app, host, job, event)
    if job["mode"] == "capture":
        result = capture(app, host, job, event, root)
        if job.get("finish"):
            from .training import _finish

            path = Path(job["out"])
            event("postprocess", **_info(host, None))
            rgb = _finish(
                app,
                host,
                path,
                path / "rgb",
                names=job["finish_names"],
                preset=job["finish"],
                event=event,
            )
            result["rgb"] = {
                key: rgb[key] for key in ("render_id", "decoded", "duration_s")
            }
        return result
    raise ValueError("Unsupported job mode")
