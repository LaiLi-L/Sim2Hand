"""Opt-in synchronous RGB on a portable host. No sensor work by default."""

from contextlib import ExitStack, contextmanager

from ...shard import Shards
from ...storage import write_json
from ...workflow import publish_live
from .bundle import PROFILE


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
