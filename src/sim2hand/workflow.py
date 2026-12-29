"""Standalone desktop operations. Host-mode users need only attach()."""

from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
import os

from .config import Config
from .episode import inspect_episode
from .runtime import launch, preflight_only
from .storage import write_json, digest


def host_binding(path):
    """Pin an explicit, reviewed script. Never resolve an executable from episode data."""
    path = Path(path).expanduser().resolve(strict=True)
    if not path.is_file() or path.suffix != ".py":
        raise ValueError("Select a trusted local Python host script")
    return dict(host=str(path), host_sha256=digest(path))


def host_job(host, out, args):
    from uuid import uuid4

    binding = host if isinstance(host, dict) else host_binding(host)
    if host_binding(binding["host"]) != binding:
        raise ValueError(
            "Host script changed. Review the file and restart the launcher."
        )
    return dict(
        mode="host", out=str(out), args=list(args), capture_id=uuid4().hex, **binding
    )


@contextmanager
def _attempt(out, *, allow_empty=False):
    """Reserve a fresh output, or retry a failure that never started Kit."""
    try:
        out.mkdir(parents=True)
    except FileExistsError:
        if not preflight_only(out) and not (
            allow_empty and out.is_dir() and not any(out.iterdir())
        ):
            raise FileExistsError(
                f"Choose a new output directory. Already used: {out}"
            ) from None
    # Two CLI/Studio requests can pass the initial path check at the same time.
    claim = out / ".s2h-claim"
    claim.mkdir()
    try:
        if any(p != claim for p in out.iterdir()) and not preflight_only(
            out, _claim=claim
        ):
            raise FileExistsError(f"Output changed before launch: {out}")
        yield
    finally:
        claim.rmdir()


def capture_host(host, out, *, args=(), **runtime):
    """Use the configured Kit Python without imposing a scene factory or a new control loop."""
    out = Path(out).resolve()
    job = host_job(host, out, args)
    with _attempt(out):
        run = launch(job, out / "logs", **runtime)
    report = inspect_episode(out)
    if report["backend"] != "isaac" or report["frames"] != run["result"]["samples"]:
        raise ValueError("Expected a completed Isaac capture")
    run["result"]["profile"] = report["profile"]
    write_json(out / "capture.json", run)
    return run


def publish_live(out, specs, shards):
    """Only verified, complete camera files can be reused by offline rendering."""
    from .render import check_file, identity, quality
    from .episode import metadata

    meta = metadata(out)
    live = {}
    for spec in specs:
        name = spec["id"]
        temp = Path(shards[name])
        check = check_file(temp, out, meta, spec)
        dest = out / "live" / (name + ".hdf5")
        dest.parent.mkdir(exist_ok=True)
        os.replace(temp, dest)
        live[name] = dict(sha256=digest(dest), check=check, spec=spec)
    write_json(
        out / "live" / "index.json",
        dict(
            source=identity(meta),
            quality=quality(meta["scene"]["profile"]),
            streams=live,
        ),
    )
    return list(live)


def collect(
    out,
    *,
    config=None,
    steps=None,
    variant="desk",
    width=320,
    diagnostic=False,
    seed=1,
    bare=False,
    specs=None,
    shards=None,
    fixed_preview=False,
    shuttle=False,
    save_preview=False,
    keyboard=False,
    intents=None,
    finish=None,
    names=None,
    **runtime,
):
    out = Path(out).resolve()
    config = config or Config()
    if variant == "panda":
        from .adapters.isaac.handover import DEMO_STEPS

        if keyboard or intents:
            raise ValueError(
                "Panda handover uses scripted joint targets. Select desk for keyboard input."
            )
        if steps is None and not diagnostic:
            steps = DEMO_STEPS
    if save_preview and (config.preset != "low-vram" or bare or not config.preview_fps):
        raise ValueError(
            "Saving a viewport requires an attached, visible low-vram capture"
        )
    if config.preset == "serial":
        raise ValueError("Use serial only for offline rendering")
    if (keyboard or intents) and (
        bare or diagnostic or shuttle or fixed_preview or (keyboard and intents)
    ):
        raise ValueError("Select one input source for a normal attached desk")
    if keyboard and (not config.preview_fps or config.preset != "low-vram"):
        raise ValueError("Keyboard controls need a visible, refreshing preview")
    if keyboard and steps is None:
        steps = 3600
    if intents:
        from .devices import replay

        intents = str(Path(intents).resolve(strict=True))
        size = sum(1 for _ in replay(intents))
        if steps is not None and steps != size:
            raise ValueError("Use one intent per command, or leave --steps unspecified")
        steps = size
    if steps is None:
        steps = 690 if diagnostic else 420
    if (
        type(steps) is not int
        or steps < 1
        or not 0 < config.record_hz <= 60
        or config.preview_fps > 60
        or (not bare and steps * config.record_hz < 60)
    ):
        raise ValueError("Choose positive steps and a capture rate in (0,60]")
    if variant not in ("desk", "bench", "panda"):
        raise ValueError("Unknown public scene")
    if save_preview:
        from fractions import Fraction
        import warnings
        from .showcase import PREVIEW_LIMIT

        count = int(steps * Fraction(str(config.record_hz)) / 60)
        if diagnostic or count > PREVIEW_LIMIT:
            warnings.warn(
                f"Viewport recording requested for up to {count} samples. "
                f"Standalone playback requires a non-diagnostic episode with at most {PREVIEW_LIMIT} samples. "
                "Shorten the run or omit --save-preview to avoid storing unused viewport images.",
                UserWarning,
                stacklevel=2,
            )
    if (out / "manifest.json").exists() or (out / "trajectory.hdf5").exists():
        raise FileExistsError(
            f"{out} already contains an episode. Choose a new directory."
        )
    from .adapters.isaac.desk import training_views

    registered = training_views(variant, width)
    plan = config.resolve(registered)
    finish_names = None
    if finish is not None:
        from .render import select_views

        if finish not in ("reuse", "parallel", "auto"):
            raise ValueError(
                "Choose reuse, parallel or auto to finish within the session"
            )
        if (
            config.preset != "minimal"
            or bare
            or specs
            or shards
            or any(v["effective"] == "live" for v in plan["cameras"].values())
        ):
            raise ValueError(
                "In-session rendering needs a headless state-only capture without live cameras"
            )
        finish_names = [v["id"] for v in select_views(registered, names)]
    elif names is not None:
        raise ValueError("Use finish= to select in-session render views")
    if specs is None:
        specs = [
            s for s in registered if plan["cameras"][s["id"]]["effective"] == "live"
        ]
    if specs and (bare or steps * config.record_hz < 60):
        raise ValueError("Live image capture requires at least one recorded sample")
    local_shards = specs and shards is None
    if local_shards:
        shards = {s["id"]: str(out / "live" / (s["id"] + ".inprogress")) for s in specs}
    job = dict(
        mode="capture",
        out=str(out),
        steps=steps,
        variant=variant,
        camera_width=width,
        diagnostic=diagnostic,
        seed=seed,
        bare=bare,
        specs=specs or [],
        shards=shards or {},
        config=asdict(config),
        visible=config.preset == "low-vram",
        fixed_preview=fixed_preview,
        shuttle=shuttle,
        save_preview=save_preview,
        keyboard=keyboard,
        intents=intents,
    )
    if finish:
        job.update(finish=finish, finish_names=finish_names)
    with _attempt(out, allow_empty=True):
        if local_shards:
            (out / "live").mkdir(exist_ok=True)
        run = launch(job, out / "logs", **runtime)
    result = run["result"]
    if keyboard:
        steps = result["controls"]
    if result["physical_steps"] != 2 * steps:
        raise ValueError("Host physics count mismatch")
    if not bare:
        report = inspect_episode(out)
        if report["frames"] != result["samples"] or report["controls"] != steps:
            raise ValueError("Writer and host counts do not agree")
        if specs:
            run["live"] = publish_live(out, specs, shards)
        if finish:
            from .render import inspect_render

            final = inspect_render(out / "rgb")
            if (
                final["cameras"] != finish_names
                or final["episode_id"] != report["episode_id"]
                or final["decoded"] != result["samples"] * len(finish_names)
            ):
                raise ValueError("Incomplete in-session RGB output")
    run["plan"] = plan
    if keyboard or intents:
        run["input_sha256"] = digest(out / "input.jsonl")
    if save_preview:
        run["preview_sha256"] = digest(out / "preview" / "index.json")
    write_json(out / "capture.json", run)
    return run


def episode_plan(source, *, restorer=None):
    """Read an existing capture on the CPU. Do not import user code or open a USD stage."""
    from .episode import metadata
    from .render import (
        RIGID,
        PORTABLE,
        PANDA,
        VERSION,
        validate_factory,
        identity,
        check_live,
        validate_spec,
    )
    from .adapters.isaac.bundle import verified_files
    from .pressure import writer_summary, capture_trend

    source = Path(source).resolve()
    report = inspect_episode(source, images=False)
    meta = metadata(source, verify=False)
    scene = meta["scene"]
    profile = scene["profile"]
    job = dict(specs=scene.get("cameras", []), capture_config=meta["plan"]["requested"])
    if scene["backend"] != "isaac" or profile not in (PORTABLE, PANDA, VERSION, RIGID):
        raise ValueError(
            "Capture-only adapter. Re-record with portable=True or use a registered restorer."
        )
    if restorer is not None and profile != RIGID:
        raise ValueError("This episode does not need a Python restorer")
    if report["missing_ticks"] or report["missed"]:
        raise ValueError(
            f"Incomplete command stream ({report['missing_ticks']} missing ticks, "
            f"{report['missed']} missed deadlines). Inspect the source and record a complete episode."
        )
    specs = job["specs"]
    if not 1 <= len(specs) <= 16:
        raise ValueError("Choose 1 to 16 cameras")
    Config(preset="serial").resolve(specs)
    for spec in specs:
        validate_spec(spec, scene)
    recorded = check_live(source, meta, images=False)
    if profile == PORTABLE:
        verified_files(source / "scene", scene["asset"])
        job.update(source=str(source), portable=identity(meta))
    elif profile == RIGID:
        job.update(
            restorer=str(validate_factory(scene, restorer)),
            restorer_sha256=scene["asset"]["sha256"],
            source=str(source),
        )
    else:
        job.update(
            variant=scene["variant"],
            diagnostic=scene["diagnostic"],
            seed=scene.get("seed", 1),
            camera_width=job["specs"][0]["resolution"][0],
        )
    return dict(
        profile=profile,
        frames=report["frames"],
        controls=report["controls"],
        mounts=scene.get("mounts", []),
        bodies=scene.get("objects", []),
        joints=scene["joints"],
        cameras=meta["plan"]["cameras"],
        recorded_live=list(recorded),
        missing_ticks=report["missing_ticks"],
        missed=report["missed"],
        writer=writer_summary(meta),
        capture_memory=capture_trend(source),
        scene_files=len(scene.get("asset", {}).get("files", {})),
    ), job


def probe(
    out,
    *,
    width=320,
    variant="desk",
    restorer=None,
    episode=None,
    host=None,
    args=(),
    watch_frames=24,
    target_hz=None,
    camera_config=None,
    **runtime,
):
    """Profile a built-in or trusted rigid scene without recording a trajectory."""
    from .adapters.isaac.desk import training_views
    from .diagnosis import summarize_probe, write_probe

    out = Path(out).resolve()
    if type(watch_frames) is not int or not 1 <= watch_frames <= 600:
        raise ValueError("Choose 1 to 600 camera groups for --watch-frames")
    if target_hz is not None and (
        type(target_hz) not in (float, int) or not 0 < target_hz <= 1000
    ):
        raise ValueError("Choose a positive target rate up to 1000 Hz")
    job = dict(mode="probe", visible=True, watch_frames=watch_frames)
    if camera_config is not None and (
        host is not None
        or episode is not None
        or restorer is not None
        or not isinstance(camera_config, dict)
        or not set(camera_config) <= {"cameras", "consumers"}
    ):
        raise ValueError("Camera overrides are only valid for built-in probes")
    capture = None
    if variant not in ("desk", "bench", "panda") or (
        restorer is not None and variant != "desk"
    ):
        raise ValueError("Choose a built-in scene or --restorer")
    if host is not None:
        if (
            restorer is not None
            or episode is not None
            or variant != "desk"
            or width != 320
        ):
            raise ValueError("Use --host by itself for a trusted portable setup")
    elif episode is not None:
        if variant != "desk" or width != 320:
            raise ValueError("Recorded scenes use their own variant and camera sizes")
        capture, settings = episode_plan(episode, restorer=restorer)
        job.update(settings)
    elif restorer is None:
        job.update(
            variant=variant, camera_width=width, specs=training_views(variant, width)
        )
        if camera_config:
            Config(**camera_config).resolve(job["specs"])
            job["capture_config"] = camera_config
    else:
        path = Path(restorer).resolve(strict=True)
        if width != 320 or not path.is_file() or path.suffix != ".py":
            raise ValueError(
                "Choose a trusted .py scene builder and use its declared camera sizes"
            )
        job.update(restorer=str(path), restorer_sha256=digest(path))
    job["target_hz"] = target_hz or job.get("capture_config", {}).get("record_hz", 5)
    with _attempt(out, allow_empty=True):
        if host is not None:
            from .adapters.isaac.setup import probe_host

            run = probe_host(job, out, host, args, target_hz, runtime)
        else:
            run = launch(job, out / "logs", **runtime)
    if capture:
        run["capture"] = {k: capture[k] for k in ("writer", "capture_memory")}
    summarize_probe(run)
    write_json(out / "diagnosis.json", run)
    write_probe(run, out / "diagnosis.html")
    return run
