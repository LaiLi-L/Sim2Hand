"""CPU protocol checks for a bounded, single-product, multi-view worker."""

import importlib
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from sim2hand.adapters.isaac import jobs
from sim2hand.adapters.isaac.desk import specs
from sim2hand.adapters.isaac.vision import CameraGroup
from sim2hand.cli import parser
from sim2hand.geometry import camera_pose
from sim2hand.render import inspect_render, render, version_path
from sim2hand.storage import digest
from sim2hand.workbench import SCHEMA, plan, terminal_command
from test_render import source


class Lens:
    def get_render_product_path(self):
        return "single"

    def set_horizontal_aperture(self, width, *, maintain_square_pixels):
        assert width == 2 and maintain_square_pixels

    def set_focal_length(self, focal):
        self.focal = focal

    def set_clipping_range(self, near_distance, far_distance):
        self.limits = (near_distance, far_distance)


class Group(CameraGroup):
    """No GPU. Exercise the actual retarget, pass loop, shard and merge code."""

    def __init__(self, spec, warmups):
        self.specs = [spec]
        name = spec["id"]
        self.devices = {name: Lens()}
        self.products = {"single": name}
        self.frames = {name: 0}
        self.warmups = warmups
        self._lens(self.devices[name], spec)

    def warm(self, state, n):
        name, camera = next(iter(self.devices.items()))
        self.warmups.append((name, n, camera.focal, camera.limits))
        self.frames[name] += n

    def read(self, state):
        spec = self.specs[0]
        name = spec["id"]
        mounts = dict(zip(["left_tool", "right_tool"], state["mounts"], strict=True))
        self.frames[name] += 1
        w, h = spec["resolution"]
        return {
            name: dict(
                rgb=np.full((h, w, 3), self.frames[name], dtype=np.uint8),
                frame_id=self.frames[name],
                pose=camera_pose(spec, mounts),
                attempts=1,
                elapsed=0.01,
                errors=np.zeros(4),
                physics_delta=0,
                time_delta=0.0,
            )
        }


class Host:
    def restore(self, state):
        self.state = state


class Meter:
    counts = {}

    def close(self):
        pass


@pytest.fixture
def worker(monkeypatch):
    calls, warmups, stop = [], [], []

    def cameras(app, host, job, event, views, state, stack):
        assert len(views) == 1
        group = Group(views[0], warmups)
        group.warm(state, job["warmup"])
        return group

    def launch(job, folder, **kwargs):
        assert job["reuse"] is True
        calls.append([s["id"] for s in job["specs"]])
        if stop:
            job.update(test_stop_after=7, test_stop_camera=stop.pop())
        result = jobs.render(None, Host(), job, lambda *a, **k: None)
        assert len(result["passes"]) == len(calls[-1])
        assert all(p["training_products"] == ["single"] for p in result["passes"])
        return dict(result=result)

    monkeypatch.setattr(jobs, "_render_products", lambda host: ["single"])
    monkeypatch.setattr(
        jobs,
        "_info",
        lambda host, group: dict(
            camera_ids=list(group.devices), training_products=list(group.products)
        ),
    )
    monkeypatch.setattr(jobs, "_cameras", cameras)
    monkeypatch.setattr(jobs, "FrameMeter", Meter)
    monkeypatch.setattr("sim2hand.render.launch", launch)
    return calls, warmups, stop


def test_same_raster_reuses_one_product_and_restores_the_lens(tmp_path, worker):
    src, out = tmp_path / "episode", tmp_path / "views"
    source(src)
    calls, warmups, _ = worker
    cameras = specs()
    cameras[1].update(fx_px=174.0, clip_m=[0.02, 9])
    result = render(src, out, preset="reuse", cameras=cameras)
    assert calls == [["high", "left", "right"]]
    assert result["decoded"] == 36
    assert result["released_cache_bytes"] > 0
    assert not list((out / "cache").glob("*.hdf5"))
    assert warmups == [
        (c["id"], 3, c["fx_px"] / 160, tuple(c.get("clip_m", (0.005, 10.0))))
        for c in cameras
    ]
    with h5py.File(version_path(out) / "images.hdf5", "r") as images:
        for i, name in enumerate(calls[0]):
            np.testing.assert_array_equal(
                images[f"streams/{name}/frame_id"][:], np.arange(4, 16) + i * 15
            )
    assert (
        render(src, out, preset="reuse", cameras=cameras)["render_id"]
        == result["render_id"]
    )
    assert len(calls) == 1
    cameras[1].update(fx_px=177.5)
    render(src, out, preset="reuse", cameras=cameras)
    assert calls[-1] == ["left"]
    assert inspect_render(out)["decoded"] == 36


def test_corrupt_publication_is_replaced_without_losing_old_version(tmp_path, worker):
    src, out = tmp_path / "recording", tmp_path / "rgb"
    source(src)
    render(src, out, preset="reuse")
    old = version_path(out)
    with h5py.File(old / "images.hdf5", "r+") as h:
        h["streams/left/sample_id"][0] = 4
    with pytest.raises(ValueError, match="digest"):
        inspect_render(out)
    repaired = render(src, out, preset="reuse")
    assert repaired["render_id"] != old.name and old.exists()
    assert len(worker[0]) == 2
    assert inspect_render(out)["decoded"] == 36
    for p in (out / "cache").glob("*.json"):
        p.unlink()
    again = render(src, out, preset="reuse")
    assert again["render_id"] == repaired["render_id"]
    assert all(s.get("reused") for s in again["stages"])
    assert len(worker[0]) == 2


def test_invalid_cache_pointer_never_reads_a_different_version(tmp_path, worker):
    src, out = tmp_path / "recording", tmp_path / "rgb"
    source(src)
    render(src, out, preset="reuse")
    cache = out / "cache"
    for file in cache.glob("*.json"):
        receipt = json.loads(file.read_bytes())
        if receipt["check"]["camera"] == "high":
            receipt["version"] = "../../somewhere"
            file.write_text(json.dumps(receipt), encoding="utf-8")
    render(src, out, preset="reuse", names=["high", "right"])
    assert worker[0][-1] == ["high"]
    assert inspect_render(out)["cameras"] == ["high", "right"]


def test_unchanged_source_uses_no_worker_but_checks_every_image(tmp_path, worker):
    src, out = tmp_path / "recording", tmp_path / "rgb"
    source(src)
    render(src, out, preset="reuse")
    forced = render(src, out, preset="reuse", force=True)
    assert len(worker[0]) == 2
    log = render(src, out, preset="reuse")
    assert log["render_id"] == forced["render_id"] and log["decoded"] == 36
    assert len(worker[0]) == 2
    with h5py.File(src / "trajectory.hdf5", "r+") as f:
        f["samples/control_id"][0] = 4
    with pytest.raises(ValueError, match="digest"):
        render(src, out, preset="reuse")
    assert len(worker[0]) == 2


def test_mixed_resolution_batches_preserve_requested_order(tmp_path, worker):
    src, out = tmp_path / "recording", tmp_path / "rgb"
    source(src)
    cameras = specs()
    cameras[1].update(resolution=[64, 48], fx_px=33)
    render(src, out, preset="reuse", cameras=cameras)
    assert worker[0] == [["high", "right"], ["left"]]
    assert inspect_render(out)["cameras"] == ["high", "left", "right"]


def test_resume_a_worker_that_failed_on_its_second_view(tmp_path, worker):
    src, out = tmp_path / "recording", tmp_path / "rgb"
    source(src)
    calls, _, stop = worker
    stop.append("left")
    with pytest.raises(RuntimeError, match="Recovery test"):
        render(src, out, preset="reuse")
    assert not (out / "render.json").exists()
    cache = out / "cache"
    assert not list(cache.glob("*.inprogress")) and not list(cache.glob("*.ready"))
    (first,) = cache.glob("*.hdf5")
    checksum = digest(first)
    log = json.loads((out / "last-run.json").read_bytes())
    assert log["status"] == "incomplete" and log["stages"][0]["sha256"] == checksum
    result = render(src, out, preset="reuse")
    assert calls == [["high", "left", "right"], ["left", "right"]]
    assert result["stages"][0] == dict(camera="high", reused=True, sha256=checksum)
    assert inspect_render(out)["decoded"] == 36


def test_callback_failure_preserves_every_closed_view(tmp_path, worker):
    src, out = tmp_path / "recording", tmp_path / "rgb"
    source(src)

    def stop(name):
        raise RuntimeError("client stopped at " + name)

    with pytest.raises(RuntimeError, match="client stopped at high"):
        render(src, out, preset="reuse", after_camera=stop)
    assert not (out / "render.json").exists()
    assert len(list((out / "cache").glob("*.hdf5"))) == 3
    assert not list((out / "cache").glob("*.ready"))
    render(src, out, preset="reuse")
    assert worker[0] == [["high", "left", "right"]]
    assert inspect_render(out)["decoded"] == 36


def test_partial_merge_keeps_the_old_version_and_no_staging_copy(
    tmp_path, worker, monkeypatch
):
    src, out = tmp_path / "recording", tmp_path / "rgb"
    source(src)
    render(src, out, preset="reuse", names=["high"])
    old = version_path(out)

    def fail(path, *args):
        path.write_bytes(b"interrupted merge")
        raise OSError("volume full")

    with monkeypatch.context() as m:
        m.setattr("sim2hand.render._merge", fail)
        with pytest.raises(OSError, match="volume full"):
            render(src, out, preset="reuse")
    assert version_path(out) == old and inspect_render(out)["decoded"] == 12
    assert list((out / "versions").iterdir()) == [old]
    assert render(src, out, preset="reuse")["decoded"] == 36
    assert worker[0] == [["high"], ["left", "right"]]


def test_damaged_checkpoint_does_not_discard_other_cameras(
    tmp_path, worker, monkeypatch
):
    src, out = tmp_path / "recording", tmp_path / "rgb"
    source(src)
    launch = importlib.import_module("sim2hand.render").launch

    def corrupt(job, folder, **kwargs):
        run = launch(job, folder, **kwargs)
        Path(job["shards"]["left"]).with_suffix(".ready").write_bytes(b"damaged")
        return run

    with monkeypatch.context() as m:
        m.setattr("sim2hand.render.launch", corrupt)
        with pytest.raises(OSError):
            render(src, out, preset="reuse")
    assert not (out / "render.json").exists()
    assert not list((out / "cache").glob("*.ready"))
    assert json.loads((out / "last-run.json").read_bytes())["invalid_views"] == ["left"]
    assert render(src, out, preset="reuse")["decoded"] == 36
    assert worker[0] == [["high", "left", "right"], ["left"]]


def test_recipe_and_cli_choose_the_same_mode(tmp_path):
    src, out = tmp_path / "recording", tmp_path / "rgb"
    source(src)
    recipe = dict(schema=SCHEMA, operation="render", source="recording", out="rgb")
    assert (
        parser().parse_args(["render", str(src), "--out", str(out)]).preset == "serial"
    )
    for preset in ("serial", "reuse"):
        command = terminal_command(
            plan(dict(recipe, render_preset=preset), tmp_path),
            tmp_path,
            powershell=False,
        )
        assert f"--preset {preset}" in command["command"]
    with pytest.raises(ValueError):
        plan(dict(recipe, render_preset="parallel"), tmp_path)
    with pytest.raises(ValueError):
        plan(dict(recipe, operation="inspect", render_preset="reuse"), tmp_path)
    with pytest.raises(ValueError, match="Choose preset"):
        render(src, out, preset="reuse", serial=False)
    with pytest.raises(ValueError, match="Unknown render"):
        render(src, out, preset="invalid")
    assert not out.exists()
