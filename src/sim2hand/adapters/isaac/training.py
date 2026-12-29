"""Opt-in synchronous RGB on a portable host. No sensor work by default."""

from contextlib import ExitStack, contextmanager

from ...shard import Shards
from ...storage import write_json
from ...workflow import publish_live
from .bundle import PROFILE


def render_before_close(app, session, out, *, names=None, preset="reuse", width=None):
    """Render the completed take before closing a dedicated standalone Kit job.

    Call after leaving attach(), as the last use of this world. Reconstruction
    sets poses and clears velocities. Use s2h render in a separate process if the
    host must continue stepping or owns live sensors.
    """
    from ...episode import metadata
    from ...render import identity

    if not session.closed or session.manifest.get("status") != "complete":
        raise ValueError("Finish recording successfully before rendering")
    source = metadata(session.path)
    if identity(source) != identity(session.manifest):
        raise ValueError("This recording changed after capture")
    if source["scene"]["profile"] != PROFILE:
        raise ValueError("Use a portable Isaac scene for in-session rendering")
    session.adapter._check_bodies()
    return _finish(
        app,
        session.adapter,
        session.path,
        out,
        names=names,
        preset=preset,
        width=width,
        source=source,
    )


def _finish(
    app,
    host,
    path,
    out,
    *,
    names=None,
    preset="reuse",
    width=None,
    source=None,
    event=None,
):
    """Run the standard checkpoint, decode and publication path in this worker."""
    import time

    from ...episode import metadata
    from ...render import identity, render
    from .jobs import render as render_job

    if preset not in ("reuse", "parallel", "auto"):
        raise ValueError("Choose reuse, parallel or auto for in-session rendering")
    if source is None:
        source = metadata(path)
    scene = source["scene"]
    if scene.get("backend") != "isaac" or scene.get("recorded_live"):
        raise ValueError(
            "Use a dedicated, state-only Isaac capture without live cameras"
        )
    if any(v["effective"] == "live" for v in source["plan"]["cameras"].values()):
        raise ValueError(
            "Keep live sensors with the host and render in a separate worker"
        )
    registered = dict(scene)
    registered.pop("recorded_live", None)
    if identity(registered) != identity(host.describe()):
        raise ValueError("The active scene does not match the recorded scene")
    stamp = host.stamp()

    def run(job, logs):
        if host.stamp() != stamp or identity(metadata(path)) != identity(source):
            raise RuntimeError("The scene or recording changed before the render pass")
        start = time.perf_counter()
        result = render_job(app, host, job, event or (lambda *a, **kw: None))
        if host.stamp() != stamp:
            raise RuntimeError("Rendering advanced the simulation")
        return dict(
            result=result, in_session=True, duration_s=time.perf_counter() - start
        )

    return render(
        path, out, preset=preset, names=names, width=width, _run_in_session=run
    )


def training_specs(scene, plan):
    if scene.get("profile") != PROFILE:
        raise ValueError(
            "Use IsaacAdapter.from_scene(..., portable=True) for live training RGB"
        )
    selected = []
    for spec in scene["cameras"]:
        entry = plan["cameras"][spec["id"]]
        if entry["effective"] == "live" and set(entry["consumers"]) <= {
            "training",
            "offline",
        }:
            selected.append(spec)
    return selected


@contextmanager
def recording(app, rec):
    """The host keeps all sensor inputs used for control, feedback or preview."""
    from .jobs import _cameras

    scene = rec.adapter.describe()
    specs = training_specs(scene, rec.config.resolve(scene["cameras"]))
    # Freeze the unmodified scene before creating training RenderProducts.
    with rec, ExitStack() as resources:
        rec.desc["recorded_live"] = [s["id"] for s in specs]
        if specs:
            folder = rec.path / "live"
            folder.mkdir()
            paths = {s["id"]: folder / (s["id"] + ".inprogress") for s in specs}
            group = _cameras(
                app,
                rec.adapter,
                {},
                lambda *a, **kw: None,
                specs,
                rec.last_state,
                resources,
            )
            rec.live_products = dict(group.products)
            shards = resources.enter_context(Shards(dict(shards=paths), specs))

            def append(frame, segment, control, state):
                shards.append(frame, segment, control, group.read(state))

            rec._sample_sink = append
            resources.callback(setattr, rec, "_sample_sink", None)
        yield rec
    if specs:
        try:
            publish_live(rec.path, specs, paths)
        except BaseException as exc:
            rec.manifest.update(
                status="incomplete", reason=f"Cannot publish live RGB: {exc}"
            )
            write_json(rec.path / "manifest.json", rec.manifest)
            raise
