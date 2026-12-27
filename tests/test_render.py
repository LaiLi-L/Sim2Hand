"""File-protocol tests use synthetic RGB only. They are not simulator measurements."""

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from sim2hand import Config, attach
from sim2hand.adapters.isaac.desk import VERSION, specs
from sim2hand.demo import CpuHost
from sim2hand.geometry import (
    alignment,
    angle_deg,
    camera_pose,
    project,
    quaternion,
    rotation,
)
from sim2hand.inspect import inspect
from sim2hand.episode import metadata
from sim2hand.render import render, exclusive, identity, quality, version_path
from sim2hand.shard import Shards
from sim2hand.showcase import image_sources
from sim2hand.storage import digest, write_json


class Fake(CpuHost):
    def describe(self):
        return dict(
            super().describe(),
            backend="isaac",
            profile=VERSION,
            asset={"version": VERSION},
            diagnostic=False,
            variant="desk",
            cameras=specs(),
            mounts=["left_tool", "right_tool"],
        )

    def snapshot(self):
        return dict(
            super().snapshot(),
            mounts=np.array([[-0.2, 0, 0.18, 1, 0, 0, 0], [0.2, 0, 0.18, 1, 0, 0, 0]]),
        )


def fake_worker(job, directory, **opts):
    with (
        h5py.File(Path(job["source"]) / "trajectory.hdf5", "r") as f,
        Shards(job, job["specs"]) as writer,
    ):
        for i, k in enumerate(f["samples/control_id"]):
            data = {}
            for spec in job["specs"]:
                mounts = dict(zip(["left_tool", "right_tool"], f["samples/mounts"][i]))
                data[spec["id"]] = dict(
                    rgb=np.full((240, 320, 3), 60 + i, dtype=np.uint8),
                    frame_id=i + 10,
                    pose=camera_pose(spec, mounts),
                    attempts=1,
                    elapsed=0.01,
                    errors=np.zeros(4),
                    physics_delta=0,
                    time_delta=0.0,
                )
            writer.append(i, 0, k, data)
    return {"result": {"samples": i + 1}, "synthetic": True}


def source(path):
    host = Fake()
    with attach(host, output=path, config=Config(record_hz=20)) as rec:
        for k in range(36):
            rec.before_step(host.q, host.q, control_id=k)
            host.step(host.q)
            rec.after_step(control_id=k)


def test_legacy_online_needs_original_views_and_a_fully_live_plan(
    tmp_path, monkeypatch
):
    from sim2hand.render import _verify_version

    src, out = tmp_path / "src", tmp_path / "rgb"
    source(src)
    monkeypatch.setattr("sim2hand.render.launch", fake_worker)
    render(src, out)
    folder = version_path(out)
    meta_path = folder / "episode" / "manifest.json"
    index_path = folder / "index.json"
    meta = json.loads(meta_path.read_bytes())
    index = json.loads(index_path.read_bytes())
    recipe = index["recipe"]
    recipe["mode"] = "online"
    names = [cam["id"] for cam in recipe["cameras"]]

    def verify():
        write_json(meta_path, meta)
        recipe["source"] = identity(meta)
        index["render_id"] = identity(recipe)
        write_json(index_path, index)
        return _verify_version(folder)

    with pytest.raises(ValueError, match="legacy live camera provenance"):
        verify()
    for entry in meta["plan"]["cameras"].values():
        entry["effective"] = "live"
    report = verify()
    assert report["image_sources"] == dict.fromkeys(names, "live")
    assert any("Legacy online" in note for note in report["notes"])
    recipe["live"] = {}
    with pytest.raises(ValueError, match="provenance"):
        verify()
    del recipe["live"]
    meta["scene"]["recorded_live"] = names
    with pytest.raises(ValueError, match="provenance"):
        verify()
    del meta["scene"]["recorded_live"]
    del meta["plan"]["cameras"][names[0]]
    with pytest.raises(ValueError, match="provenance"):
        verify()


def test_interrupt_corrupt_and_invalidate(tmp_path, monkeypatch):
    src = tmp_path / "data"
    out = tmp_path / "renders"
    source(src)
    calls = []

    def fail(job, folder, **kw):
        calls.append(job["specs"][0]["id"])
        if calls == ["high", "left"]:
            Path(job["shards"]["left"]).write_bytes(b"partial file")
            raise RuntimeError("Injected second camera abort")
        return fake_worker(job, folder, **kw)

    monkeypatch.setattr("sim2hand.render.launch", fail)
    before = digest(src / "trajectory.hdf5")
    with pytest.raises(RuntimeError, match="abort"):
        render(src, out)
    first = next((out / "cache").glob("*.hdf5"))
    high_digest = digest(first)
    assert not (out / "render.json").exists()
    log = render(src, out)
    assert calls == ["high", "left", "left", "right"]
    assert digest(first) == high_digest
    assert log["decoded"] == 36 and inspect(out)["decoded"] == 36
    assert render(src, out)["render_id"] == log["render_id"]
    assert len(calls) == 4
    cameras = specs()
    cameras[1]["offset"][1] -= 0.02
    updated = render(src, out, cameras=cameras)
    assert calls[-1] == "left" and len(calls) == 5
    assert log["render_id"] != updated["render_id"]
    first.write_bytes(b"corrupt")
    render(src, out, cameras=cameras)
    assert calls[-1] == "high" and len(calls) == 6
    assert digest(src / "trajectory.hdf5") == before
    target = version_path(out) / "images.hdf5"
    with h5py.File(target, "r+") as f:
        f["streams/right/sample_id"][0] = 1
    with pytest.raises(ValueError, match="digest"):
        inspect(out)


def test_live_shard_is_part_of_render_identity(tmp_path, monkeypatch):
    src, out = tmp_path / "state", tmp_path / "renders"
    source(src)
    monkeypatch.setattr("sim2hand.render.launch", fake_worker)
    live = src / "live"
    live.mkdir()
    path = live / "high.hdf5"
    camera = specs()[0]
    assert camera["id"] == "high"
    fake_worker(dict(source=src, specs=[camera], shards={"high": path}), src)

    def publish():
        streams = {"high": dict(spec=camera, sha256=digest(path))}
        write_json(
            live / "index.json",
            dict(
                source=identity(metadata(src)),
                quality=quality(VERSION),
                streams=streams,
            ),
        )
        run = render(src, out)
        assert run["stages"][0] == {"live": "high"}
        recipe = json.loads(
            (version_path(out) / "index.json").read_text(encoding="utf8")
        )["recipe"]
        assert recipe["mode"] == "hybrid-serial" and recipe["live"] == {
            "high": digest(path)
        }
        capture = {"result": {"camera_ids": ["high"], "training_products": ["one"]}}
        with h5py.File(version_path(out) / "images.hdf5", "r") as f:
            origins = image_sources(src, capture, recipe, f["streams"])
            assert origins == {
                "captured": ["high"],
                "live": ["high"],
                "mode": "hybrid-serial",
            }
            with pytest.raises(ValueError, match="provenance"):
                image_sources(src, capture, dict(recipe, live={}), f["streams"])
            with pytest.raises(ValueError, match="live source changed"):
                image_sources(
                    src, capture, dict(recipe, live={"high": "0" * 64}), f["streams"]
                )
            changed = dict(f["streams/high"])
            changed["jpeg"] = list(changed["jpeg"])
            changed["jpeg"][0] = np.array([255], dtype=np.uint8)
            with pytest.raises(ValueError, match="merged frames differ"):
                image_sources(src, capture, recipe, {"high": changed})
        return run["render_id"]

    first = publish()
    from sim2hand.report import write_report

    raw = inspect(src)
    assert raw["image_layout"] == "recording"
    assert raw["image_sources"] == {"high": "live"} and raw["decoded"] == 12
    assert raw["cameras"] == ["high"]
    html = tmp_path / "live.html"
    write_report(src, raw, html)
    assert "data:image/jpeg;base64," in html.read_text(encoding="utf-8")
    mixed = inspect(out)
    assert mixed["image_layout"] == "merged" and mixed["decoded"] == 36
    assert mixed["image_sources"] == {
        "high": "live",
        "left": "offline",
        "right": "offline",
    }
    assert "live and reconstructed" in mixed["capabilities"]["renderable"]
    one = tmp_path / "only-captured"
    assert render(src, one, preset="reuse", names=["high"])["released_cache_bytes"] > 0
    online = inspect(one)
    assert online["image_sources"] == {"high": "live"} and online["decoded"] == 12
    assert "validated live" in online["capabilities"]["renderable"]
    assert render(src, out)["render_id"] == first
    # Same episode and camera, different valid live file. A stale index cannot
    # silently reuse the cache. Refreshing the index must publish a new version.
    with h5py.File(path, "r+") as f:
        f["frame_id"][:] += 100
    with pytest.raises(ValueError, match="online shard changed"):
        render(src, out)
    with pytest.raises(ValueError, match="online shard changed"):
        inspect(src)
    assert inspect(src, images=False)["decoded"] == 0
    assert publish() != first
    assert (out / "versions" / first / "images.hdf5").exists()


def test_motion_identity():
    x = np.c_[np.linspace(30, 250, 18), np.linspace(150, 170, 18)]
    assert alignment(x, x)["best_lag"] == 0
    for delta in [-1, 1]:
        with pytest.raises(ValueError, match="phase"):
            alignment(np.roll(x, delta, axis=0), x)
    with pytest.raises(ValueError, match="phase"):
        alignment(x + np.array([70, 0]), x)
    with pytest.raises(ValueError, match="Insufficient"):
        alignment(np.zeros_like(x), np.zeros_like(x))


@pytest.mark.parametrize("width", [320, 640, 960, 1280])
def test_diagnostic_field_of_view(width):
    from sim2hand.bench import protocol
    from sim2hand.geometry import camera_pose, project

    base, scaled = [protocol(3, 3600, w)["cameras"] for w in (320, width)]
    scale = width / 320
    size = (width, width * 3 // 4)
    point = [0.1, 0.07, 0.03]
    for original, new in zip(base, scaled):
        mounts = {
            s["parent"]: np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]) for s in scaled
        }
        before = project(point, camera_pose(original, mounts), original)
        after = project(point, camera_pose(new, mounts), new)
        np.testing.assert_allclose(after, before * scale)
        assert tuple(new["resolution"]) == size
    x = np.c_[np.linspace(30, 250, 18), np.linspace(150, 170, 18)] * scale
    result = alignment(x + [scale, 0], x, size)
    assert result["p95_px"] == pytest.approx(scale)
    assert result["eligible"] == 16
    with pytest.raises(ValueError, match="phase"):
        alignment(x + [2.01 * scale, 0], x, size)
    with pytest.raises(ValueError, match="phase"):
        alignment(np.roll(x, 1, axis=0), x, size)


def test_lock(tmp_path):
    with exclusive(tmp_path):
        with pytest.raises(RuntimeError, match="writer"), exclusive(tmp_path):
            pass
    with exclusive(tmp_path):
        pass


def test_wrist_geometry():
    for q in np.eye(4):
        assert angle_deg(quaternion(rotation(q)), -q) < 1e-6
    for spec in specs():
        base = np.array([0.2, 0.6, 0.1, 0, 0, 0, 1.0])
        mount = {spec["parent"]: base} if spec["parent"] != "world" else {}
        pose = camera_pose(spec, mount)
        target = np.asarray(spec["look_at"])
        if mount:
            target = base[:3] + rotation(base[3:]) @ target
        np.testing.assert_allclose(project(target, pose, spec), [160, 120], atol=1e-7)
