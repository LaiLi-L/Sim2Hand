"""A live training view can never substitute for a policy's own sensor."""

from contextlib import nullcontext
import json
from types import SimpleNamespace

import pytest

from sim2hand import Config, attach
from sim2hand.adapters.isaac import training
from sim2hand.adapters.isaac.bundle import PROFILE
from sim2hand.demo import CpuHost
from sim2hand.episode import metadata


class Host(CpuHost):
    def describe(self):
        return dict(
            super().describe(),
            backend="isaac",
            profile=PROFILE,
            cameras=[
                dict(id="hand"),
                dict(id="policy", consumers=["policy"]),
                dict(id="top", consumers=["training"]),
            ],
        )


def test_explicit_selection_without_stealing_control_or_preview():
    scene = Host().describe()
    plan = Config(cameras={"hand": "live", "policy": "deferred"}).resolve(
        scene["cameras"]
    )
    assert plan["cameras"]["policy"]["effective"] == "live"
    assert [item["id"] for item in training.training_specs(scene, plan)] == ["hand"]
    with pytest.raises(ValueError, match="portable"):
        training.training_specs({"profile": "unknown"}, plan)


@pytest.mark.parametrize("failure", [None, "read", "publish", "deferred"])
def test_sample_sink_runs_only_on_selected_steps(tmp_path, monkeypatch, failure):
    host = Host()
    output = tmp_path / "recording"
    frames = []
    events = []

    def read(state):
        if failure == "read":
            raise ValueError("read")
        return state

    def cameras(app, adapter, job, event, specs, state, resources):
        assert [s["id"] for s in specs] == ["hand"]
        events.append("open")
        resources.callback(events.append, "close")
        return SimpleNamespace(products={"/render/hand": "hand"}, read=read)

    def publish(path, specs, paths):
        assert metadata(path)["scene"]["recorded_live"] == ["hand"]
        assert list(paths) == ["hand"] and events == ["open", "close"]
        if failure == "publish":
            raise ValueError("publish")
        events.append("publish")

    sink = SimpleNamespace(append=lambda *args: frames.append(args[:3]))
    monkeypatch.setattr("sim2hand.adapters.isaac.jobs._cameras", cameras)
    monkeypatch.setattr(training, "Shards", lambda *a: nullcontext(sink))
    monkeypatch.setattr(training, "publish_live", publish)
    config = Config(cameras={} if failure == "deferred" else {"hand": "live"})
    context = (
        pytest.raises(ValueError, match=failure)
        if failure in ("read", "publish")
        else nullcontext()
    )
    with context:
        with attach(host, output=output, config=config, isaac_app=object()) as rec:
            for i in range(36):
                rec.before_step(host.q, host.q, control_id=i + 100)
                host.step(host.q)
                rec.after_step(control_id=i + 100)
    if failure == "deferred":
        assert events == frames == [] and not (output / "live").exists()
    elif failure:
        raw = json.loads((output / "manifest.json").read_bytes())
        assert raw["status"] == "incomplete" and failure in raw["reason"]
        assert events == ["open", "close"]
    else:
        assert frames == [(0, 0, 111), (1, 0, 123), (2, 0, 135)]
        assert events == ["open", "close", "publish"]
        assert rec._sample_sink is None
