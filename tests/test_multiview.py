"""Cross-backend contracts for ordered camera selection and streamed RGB."""

from copy import deepcopy
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from sim2hand.adapters.isaac.desk import training_views
from sim2hand.adapters.isaac.training import _finish, render_before_close
from sim2hand.render import _batches, resolve_preset, select_views
from sim2hand.shard import Shards


def test_view_selection_and_intrinsics():
    spec = training_views("panda", 320)
    original = deepcopy(spec)
    views = select_views(spec, ["right", "high"], width=160)
    assert spec == original
    assert [v["id"] for v in views] == ["right", "high"]
    for new, old in zip(views, [spec[2], spec[0]]):
        assert new == dict(old, resolution=[160, 120], fx_px=old["fx_px"] / 2)
    assert resolve_preset("auto", views) == "parallel"
    assert resolve_preset("auto", spec) == "parallel"
    assert resolve_preset("auto", views[:1]) == "reuse"
    assert resolve_preset("auto", views, backend="mujoco") == "reuse"
    assert resolve_preset("preview", views, backend="mujoco") == "preview"
    with pytest.raises(ValueError):
        resolve_preset("preview", views)
    assert resolve_preset("auto", select_views(spec, width=640)) == "reuse"
    with pytest.raises(ValueError):
        resolve_preset("parallel", views, backend="mujoco")


@pytest.mark.parametrize("initial, final", [(2048, 512), (256, 256)])
def test_preview_shadows_leave_caller_model_intact(initial, final, monkeypatch):
    mj = pytest.importorskip("mujoco")
    from sim2hand.mj import view

    m = mj.MjModel.from_xml_string(
        f'<mujoco><visual><global offwidth="160" offheight="120"/>'
        f'<quality shadowsize="{initial}" offsamples="4"/></visual>'
        '<worldbody><geom type="sphere" size=".1"/></worldbody></mujoco>'
    )
    seen = []

    def capture(model, height, width):
        seen.append(
            (model.vis.quality.shadowsize, model.vis.quality.offsamples, width, height)
        )
        return SimpleNamespace(close=lambda: None)

    monkeypatch.setattr(view, "engine", lambda: SimpleNamespace(Renderer=capture))
    with view.renderer(m, (160, 120), shadow_limit=512):
        assert m.vis.quality.shadowsize == initial
    with view.renderer(m, (320, 240)):
        assert m.vis.global_.offwidth == 160
    assert seen == [(final, 4, 160, 120), (initial, 4, 320, 240)]


def test_batched_sizes_are_grouped_stably():
    spec = training_views("panda", 320)
    smaller = select_views(spec, ["left"], width=160)[0]
    mixed = [spec[0], smaller, spec[2]]
    assert _batches(mixed, "reuse") == [[spec[0], spec[2]], [smaller]]
    assert _batches(mixed, "parallel") == [mixed]
    assert _batches(mixed, "serial") == [[x] for x in mixed]
    assert _batches([], "reuse") == []
    assert _batches([], "parallel") == []


@pytest.mark.parametrize("names", [[], ["bad"], ["left", "left"], ["high", []], "high"])
def test_bad_stream_names(names):
    with pytest.raises(ValueError):
        select_views(training_views(), names)


@pytest.mark.parametrize("width", [True, 1, 8192, 320.0, -320])
def test_bad_stream_sizes(width):
    with pytest.raises(ValueError):
        select_views(training_views(), width=width)


def _output():
    return dict(
        rgb=np.zeros((24, 32, 3), dtype="uint8"),
        pose=np.zeros(7),
        frame_id=0,
        attempts=1,
        elapsed=0.1,
        errors=np.zeros(2),
        physics_delta=0,
        time_delta=0.0,
    )


def test_streaming_copies_reused_sensor_buffers(tmp_path):
    pytest.importorskip("PIL")
    paths = {k: tmp_path / (k + ".h5") for k in ("left", "right")}
    frames = {name: _output() for name in paths}
    with Shards({"shards": paths}, [{"id": n} for n in paths]) as streams:
        for i in range(131):
            for offset, data in enumerate(frames.values()):
                data["pose"][0] = i + offset
                data["frame_id"] = i
            streams.append(i, 0, i * 2, frames)
        assert streams.start == 128
        for data in frames.values():
            data["pose"].fill(-1)
    for offset, path in enumerate(paths.values()):
        with h5py.File(path, "r") as f:
            assert f.attrs["complete"]
            assert all(len(ds) == 131 for ds in f.values())
            np.testing.assert_array_equal(f["pose"][:, 0], np.arange(131) + offset)
            np.testing.assert_array_equal(f["control_id"][:], np.arange(131) * 2)


def test_streaming_rejects_partial_frames(tmp_path):
    pytest.importorskip("PIL")
    path = tmp_path / "left.h5"
    with Shards({"shards": {"left": path}}, [{"id": "left"}]) as streams:
        data = _output()
        streams.append(0, 0, 0, {"left": data})
        data["pose"] = np.zeros(6)
        with pytest.raises(ValueError, match="shape"):
            streams.append(1, 0, 1, {"left": data})
        with pytest.raises(RuntimeError, match="Previous"):
            streams.append(1, 0, 1, {"left": _output()})
    with h5py.File(path, "r") as f:
        assert not f.attrs.get("complete")


def test_in_session_rejects_an_open_session_or_live_consumers(tmp_path):
    with pytest.raises(ValueError, match="Finish recording"):
        render_before_close(None, SimpleNamespace(closed=False), tmp_path)
    scene = dict(backend="isaac")
    source = dict(scene=scene, plan={"cameras": {"wrist": {"effective": "live"}}})
    with pytest.raises(ValueError, match="live sensors"):
        _finish(None, None, tmp_path, tmp_path, source=source)
    scene["recorded_live"] = ["wrist"]
    with pytest.raises(ValueError, match="state-only"):
        _finish(None, None, tmp_path, tmp_path, source=source)
    with pytest.raises(ValueError, match="Choose"):
        _finish(None, None, tmp_path, tmp_path, source=source, preset="bogus")


@pytest.mark.parametrize("finish", [False, True])
def test_capture_prints_one_next_step(tmp_path, monkeypatch, capsys, finish):
    from sim2hand import workflow
    from sim2hand.cli import main
    from sim2hand.render import PORTABLE

    host = tmp_path / "host.py"
    host.write_text("", encoding="utf8")
    out = tmp_path / "run"
    flags = (
        ["--finish", "reuse", "--camera", "left", "--camera", "high"] if finish else []
    )

    def capture(script, path, *, args, **kwargs):
        assert script == host and path == out and args == flags
        if finish:
            (out / "rgb").mkdir(parents=True)
            (out / "rgb" / "render.json").write_text("{}", encoding="utf8")
        return dict(result=dict(controls=60, samples=5, profile=PORTABLE))

    monkeypatch.setattr(workflow, "capture_host", capture)
    assert main(["capture", str(host), "--out", str(out), "--", *flags]) == 0
    line = capsys.readouterr().out.strip().splitlines()[-1]
    if finish:
        assert "validate" in line and str(out / "rgb" / "report.html") in line
    else:
        assert "render" in line and str(out) + "-rgb" in line


def test_native_render_shares_state_and_reopens_verified_cache(tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    pytest.importorskip("PIL")
    from contextlib import contextmanager
    from sim2hand.mj import view
    from sim2hand.mj.record import record
    from sim2hand.geometry import camera_pose
    from sim2hand.mj.registry import mount_pose
    from sim2hand.render import version_path

    source, out = tmp_path / "take", tmp_path / "frames"
    names = ["wrist", "top"]
    info = record(source, task="push", steps=12, names=names)
    assert info["cameras"] == names
    actual = view.Source.restore
    calls = []

    def restore(self, group, index):
        calls.append(index)
        return actual(self, group, index)

    @contextmanager
    def gl(model, size, *, shadow_limit=None):
        assert tuple(size) == (160, 120)
        assert shadow_limit in (512, None)
        yield object()

    def frame(gl, model, data, spec, *, mount):
        parent = spec["parent"]
        mounts = {} if parent == "world" else {parent: mount_pose(data, mount)}
        return np.full((120, 160, 3), 98, dtype="uint8"), camera_pose(spec, mounts)

    monkeypatch.setattr(view, "renderer", gl)
    monkeypatch.setattr(view, "frame", frame)
    monkeypatch.setattr(view.Source, "restore", restore)
    args = dict(names=names[::-1], width=160, preset="auto")
    rendered = view.render(source, out, **args)
    assert calls == list(range(info["samples"]))
    assert rendered["decoded"] == 2 * info["samples"]
    calls.clear()
    repeated = view.render(source, out, **args)
    assert repeated["render_id"] == rendered["render_id"] and not calls
    assert all(s["reused"] for s in repeated["stages"])
    preview = view.render(source, out, **{**args, "preset": "preview"})
    assert preview["render_id"] != rendered["render_id"]
    assert calls == list(range(info["samples"]))
    calls.clear()
    resumed = view.render(source, out, **args)
    assert resumed["render_id"] == rendered["render_id"] and not calls
    (version_path(out) / "images.hdf5").write_bytes(b"corrupt")
    repaired = view.render(source, out, **args)
    assert repaired["render_id"] != rendered["render_id"]
    assert calls == list(range(info["samples"]))

    from sim2hand import iter_rgb_windows, visual
    from sim2hand.windows import windows

    split = tmp_path / "aligned"
    stats = windows(out, image_history=True, history=2, horizon=2, out=split)
    decoded = []
    original = visual.decode

    def track(jpeg, size):
        decoded.append(size)
        return original(jpeg, size)

    monkeypatch.setattr(visual, "decode", track)
    rows = list(iter_rgb_windows(split, out, names=names))
    assert len(rows) == stats["train"] == 9
    assert list(rows[-1]["rgb"]) == names
    assert rows[0]["rgb"]["top"].shape == (2, 120, 160, 3)
    assert rows[0]["action_row"].tolist() == [2, 3]
    assert len(decoded) == 2 * (len(rows) + 1)
    assert not list(iter_rgb_windows(split, out, split="eval"))
    with pytest.raises(ValueError, match="Unknown requested camera"):
        next(iter_rgb_windows(split, out, names=["missing"]))
    with pytest.raises(ValueError, match="Window data changed"):
        (split / "windows.npz").write_bytes(b"redacted")
        next(iter_rgb_windows(split, out))
