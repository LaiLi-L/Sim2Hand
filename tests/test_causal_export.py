"""Check the exporter's joins without importing any training stack."""

import json
from pathlib import Path
import shlex
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from sim2hand import Config, attach
from sim2hand.demo import CpuHost
from sim2hand.episode import metadata
from sim2hand.export import _source, check_export, export_lerobot
from sim2hand.inspect import inspect
from sim2hand.storage import digest, write_json


class Host(CpuHost):
    """Synthetic wire fixture. Only the causal state/action join is under test."""

    def describe(self):
        info = super().describe()
        info.update(
            backend="isaac",
            profile="test_capture_only",
            controller="absolute",
            action_names=["u0", "u1"],
            task="",
            synthetic=False,
        )
        return info


def capture(path: Path, *, hz=20, n=36):
    host = Host()
    with attach(host, output=path, config=Config(record_hz=hz)) as session:
        for k in range(n):
            uid = 170 + 17 * k
            session.before_step(host.q, np.array([k, -k]), control_id=uid)
            host.step(host.q)
            session.after_step(control_id=uid)
    return path


@pytest.mark.parametrize("n,keep,omitted", [(36, 11, 1), (37, 12, 0)])
def test_join_follows_recorded_ordinals_not_host_counter(tmp_path, n, keep, omitted):
    p = capture(tmp_path / "test", n=n)
    with _source(p, False, state_only=True, task="a test") as (
        info,
        q,
        u,
        t,
        streams,
        _,
    ):
        assert info["command_ids"] == [170 + 17 * 3 * (i + 1) for i in range(keep)]
        assert info["source_rows"] == list(range(keep))
        assert info["command_sources"] == [3 * i + 3 for i in range(keep)]
        assert info["observation_sources"] == [3 * i + 2 for i in range(keep)]
        assert info["cameras"] == [] and info["omitted_terminal"] == omitted
        assert streams is None and info["task"] == "a test"
        assert q.shape == (keep, 6) and u.shape == (keep, 2)
        np.testing.assert_array_equal(u[:, 0], info["command_sources"])
        np.testing.assert_allclose(np.diff(t), 1 / 20)


def test_host_can_leave_controller_unspecified(tmp_path):
    p = capture(tmp_path / "host")
    manifest = metadata(p)
    manifest["scene"].pop("controller")
    write_json(p / "manifest.json", manifest)
    with _source(p, False, state_only=True, task="custom") as (info, *_):
        assert info["action_semantics"] == "host"


def test_features_use_an_ordered_list_of_individual_axis_names():
    from sim2hand.export import _features

    labels = {"left/joint": 42.0, "right/joint": -12.0}
    features = _features(list(labels), ["right/joint", "left/joint"], {})
    # LeRobot build_dataset_frame looks up each name as a key.
    assert [labels[n] for n in features["observation.state"]["names"]] == [42, -12]
    assert [labels[n] for n in features["action"]["names"]] == [-12, 42]


@pytest.mark.parametrize("height,width", [(8192, 16), (16, 8192)])
def test_letterbox_keeps_a_pixel_for_very_wide_or_tall_images(height, width):
    from sim2hand.export import letterbox

    rgb = np.full((height, width, 3), 255, np.uint8)
    fitted = letterbox(rgb)
    assert fitted.shape == (224, 224, 3) and np.count_nonzero(fitted) == 224 * 3


def test_state_only_without_the_separate_camera_files(tmp_path):
    p = capture(tmp_path / "host")
    m = metadata(p)
    m["scene"]["recorded_live"] = ["high"]
    write_json(p / "manifest.json", m)
    with pytest.raises(ValueError, match="Missing live camera index"):
        inspect(p)
    with _source(p, False, state_only=True, task="test") as (info, q, *_):
        assert not info["cameras"] and q.shape == (11, 6)
    with (p / "trajectory.hdf5").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="Trajectory digest mismatch"):
        with _source(p, False, state_only=True, task="test"):
            pytest.fail("changed trajectory")


def test_unlabelled_or_unsupported_data_never_become_training_pairs(tmp_path):
    p = capture(tmp_path / "test")
    for kwargs, why in [({}, "state-only"), ({"state_only": True}, "task")]:
        with pytest.raises(ValueError, match=why):
            with _source(p, False, **kwargs):
                pytest.fail("unexpected export")
    for key, value, why in [
        ("diagnostic", True, "production"),
        ("synthetic", True, "production"),
    ]:
        original = metadata(p)
        modified = dict(original, scene=dict(original["scene"], **{key: value}))
        write_json(p / "manifest.json", modified)
        with pytest.raises(ValueError, match=why):
            with _source(p, False, state_only=True, task="test"):
                pytest.fail("unexpected export")
        write_json(p / "manifest.json", original)
    with pytest.raises(ValueError, match="Fixed-FPS"):
        with _source(
            capture(tmp_path / "irregular", hz=17), False, state_only=True, task="test"
        ):
            pytest.fail("irregular samples cannot be relabelled")


def segmented(path, lengths):
    host = Host()
    with attach(host, output=path, config=Config(record_hz=20)) as rec:
        for j, n in enumerate(lengths):
            if j:
                host.k = 0
                host.q[:] = j
                rec.new_segment()
            for k in range(n):
                rec.before_step(host.q, np.array([j, k]), control_id=k)
                host.step(host.q)
                rec.after_step(control_id=k)
    return path


def test_loader_single_channel_only_restores_the_last_axis():
    from sim2hand.export import _feature_axis, HORIZON

    actions = np.arange(HORIZON, dtype=np.float32)
    np.testing.assert_array_equal(
        _feature_axis(actions, (HORIZON, 1)), actions[:, None]
    )
    assert _feature_axis(np.asarray(3), (1,)).shape == (1,)
    vector = actions[:, None]
    assert _feature_axis(vector, vector.shape) is vector
    with pytest.raises(ValueError, match="Loader shape"):
        _feature_axis(actions[None, :], (HORIZON, 1))
    with pytest.raises(ValueError, match="Loader shape"):
        _feature_axis(actions, (HORIZON, 2))


def test_resets_keep_only_causal_pairs_and_restart_clocks(tmp_path):
    from sim2hand.export import _episodes

    path = segmented(tmp_path / "resets", [12, 10, 9])
    with _source(path, False, state_only=True, task="reset") as (info, q, u, t, _, _):
        assert info["episode_lengths"] == [3, 3, 2]
        assert list(_episodes(info, len(q))) == [(0, 0, 3), (1, 3, 6), (2, 6, 8)]
        assert info["source_rows"] == [0, 1, 2, 4, 5, 6, 7, 8]
        assert info["omitted_terminal"] == 2
        np.testing.assert_array_equal(u[:, 0], [0, 0, 0, 1, 1, 1, 2, 2])
        np.testing.assert_array_equal(u[:, 1], [3, 6, 9, 3, 6, 9, 3, 6])
        np.testing.assert_allclose(t[[0, 3, 6]], 1 / 20)
        np.testing.assert_allclose(q[:, 0], [-0.22] * 3 + [1] * 3 + [2] * 2)


def test_source_check_matches_the_real_export_join_without_the_loader(
    tmp_path, monkeypatch, capsys
):
    from sim2hand.cli import main
    from sim2hand.workbench import SCHEMA, execute, plan, terminal_command

    path = segmented(tmp_path / "three runs", [12, 10, 9])
    monkeypatch.setattr(
        "sim2hand.export._loader", lambda: pytest.fail("loader invoked")
    )
    report = check_export(path, state_only=True, task="Pair $trial's commands")
    check = report["export_check"]
    assert check["episode_lengths"] == [3, 3, 2]
    assert check["frames"] == 8 and check["omitted_terminal"] == 2
    assert check["state_only"] and check["rgb_images"] == 0
    assert check["state_dim"] == 6 and check["action_dim"] == 2
    assert check["loader_verified"] is False
    assert list(tmp_path.iterdir()) == [path]
    recipe = dict(
        schema=SCHEMA,
        operation="inspect",
        source=path.name,
        export_check=True,
        export_task=check["task"],
    )
    ready = plan(recipe, tmp_path)
    command = terminal_command(ready, tmp_path, powershell=False)["command"]
    args = shlex.split(command)
    assert (
        args[:2] == ["s2h", "export"]
        and "--state-only" in args
        and "--check-only" in args
    )
    assert main(args[1:]) == 0
    assert json.loads(capsys.readouterr().out) == check
    html = Path(args[args.index("--html") + 1])
    assert html.is_file() and "Pair $trial" in html.read_text(encoding="utf8")
    outcome = execute(recipe, tmp_path)
    assert outcome["summary"]["export_check"] == check
    for invalid in (
        dict(export_check=False),
        dict(export_check="on"),
        dict(export_task=" \n "),
        dict(operation="collect"),
    ):
        with pytest.raises(ValueError):
            plan(recipe | invalid, tmp_path)


def test_bad_inputs_fail_before_loading_the_training_stack(tmp_path, monkeypatch):
    from sim2hand.cli import main

    path = capture(tmp_path / "no task")
    monkeypatch.setattr(
        "sim2hand.export._loader", lambda: pytest.fail("loader invoked")
    )
    with pytest.raises(ValueError, match="Supply a task"):
        export_lerobot(path, tmp_path / "out", state_only=True)
    assert (
        main(
            [
                "export",
                str(path),
                "--out",
                str(tmp_path / "out"),
                "--html",
                str(tmp_path / "wrong.html"),
            ]
        )
        == 1
    )
    assert list(tmp_path.iterdir()) == [path]


def test_refuse_a_segment_without_supervision(tmp_path):
    path = segmented(tmp_path / "one", [12, 3])
    with pytest.raises(ValueError, match="longer segment"):
        with _source(path, False, state_only=True, task="too short"):
            pytest.fail("A segment would disappear without notice")


def test_chunked_gather_preserves_long_sparse_ordinals(tmp_path):
    from sim2hand.export import _take

    q = np.arange(20001 * 4, dtype=np.float32).reshape(20001, 4)
    with h5py.File(tmp_path / "long.hdf5", "w") as f:
        d = f.create_dataset("q", data=q, chunks=(128, 4))
        for indices in (
            np.arange(20001),
            np.arange(1, 20001, 3),
            np.array([0, 4095, 4096, 20000]),
        ):
            np.testing.assert_array_equal(_take(d, indices), q[indices])
            converted = _take(d, indices, dtype=np.float64)
            assert converted.dtype == np.float64
            np.testing.assert_array_equal(converted, q[indices])


def test_causal_blocks_compare_at_source_precision_across_boundaries():
    from sim2hand.export import _causal_observations

    ids = np.arange(1, 16400, 2)
    keep = np.arange(len(ids))
    q = np.arange(16400, dtype=np.float64)[:, None]
    times = q[:, 0] / 60
    samples = {"q": q[ids], "time": times[ids]}
    commands = {"pre_q": q.copy(), "begin": times.copy()}
    actual, clock = _causal_observations(samples, commands, keep, ids)
    assert actual.dtype == np.float32 and clock.dtype == np.float64
    np.testing.assert_array_equal(actual, q[ids])
    np.testing.assert_array_equal(clock, times[ids])
    # A single float64 ULP at the first row of block two disappears in float32.
    row = ids[4096]
    commands["pre_q"][row, 0] = np.nextafter(q[row, 0], np.inf)
    with pytest.raises(
        ValueError, match="precede.*sample 4096, command source 8193, state axis 0"
    ):
        _causal_observations(samples, commands, keep, ids)
    commands["pre_q"][row] = q[row]
    commands["begin"][ids[-1]] += 1e-4
    with pytest.raises(
        ValueError, match="Command time.*sample 8199, command source 16399"
    ):
        _causal_observations(samples, commands, keep, ids)


def test_uniform_isaac_physics_step_roundoff_is_not_a_clock_gap():
    from sim2hand.export import _validated_episodes

    n = 3000
    info = dict(backend="isaac", fps=5, source_rows=range(n))
    q = np.zeros((n, 1))
    t = 10 + np.arange(n) * 24 * float(np.float32(1 / 120))
    assert abs(t[-1] - t[0] - (n - 1) / 5) > 1e-5
    assert _validated_episodes(info, q, q, t) == [(0, 0, n)]
    # In the last minute the accumulated error budget exceeds this glitch,
    # but a local interval check still catches it.
    t[-1] -= 30e-6
    with pytest.raises(ValueError, match="Non-uniform.*segment 0, sample 2999"):
        _validated_episodes(info, q, q, t)


def test_float32_loader_time_limit_is_checked_per_segment_before_writing():
    from sim2hand.export import _validated_episodes

    n = 40964
    t = np.arange(n) / 20
    q = np.zeros((n, 1))
    info = dict(fps=20, source_rows=range(100, 100 + n))
    # At 2048.15 s the stored distance to 2048.10 s is only 0.0498046875.
    with pytest.raises(ValueError, match="float32 timestamps.*segment 0, sample 41063"):
        _validated_episodes(info, q, q, t)
    info["episode_lengths"] = [n // 2, n // 2]
    assert _validated_episodes(info, q, q, t) == [
        (0, 0, n // 2),
        (1, n // 2, n),
    ]


def test_shifted_next_state_is_rejected(tmp_path, capsys):
    from sim2hand.cli import main
    from sim2hand.ui import Workbench
    from sim2hand.workbench import SCHEMA

    p = capture(tmp_path / "test")
    meta = metadata(p)
    traj = p / "trajectory.hdf5"
    with h5py.File(traj, "r+") as file:
        file["commands/pre_q"][3, 0] += 0.1
    meta["trajectory_sha256"] = digest(traj)
    write_json(p / "manifest.json", meta)
    with pytest.raises(ValueError, match="precede"):
        with _source(p, False, state_only=True, task="test"):
            pytest.fail("next action was bound to a different initial state")
    html = tmp_path / "pairs.html"
    assert (
        main(
            [
                "export",
                str(p),
                "--state-only",
                "--task",
                "test",
                "--check-only",
                "--html",
                str(html),
            ]
        )
        == 1
    )
    failure = json.loads(capsys.readouterr().err)
    assert failure["operation"] == "export_check"
    assert failure["location"] == dict(
        stream="commands", field="pre_q", row=3, camera=None
    )
    assert [r["row"] for r in failure["context"]] == [2, 3, 4]
    assert failure["context"][1]["focus"] and "state axis 0" in html.read_text(
        encoding="utf8"
    )
    state = Workbench(tmp_path, {})
    state.start(
        dict(
            schema=SCHEMA,
            operation="inspect",
            source=p.name,
            export_check=True,
            export_task="test",
        )
    )
    state.thread.join(timeout=10)
    job = state.status()
    assert job["state"] == "failed" and job["advice"] == failure["next"]
    saved = tmp_path / ".s2h-reports" / (job["report"] + ".json")
    assert json.loads(saved.read_bytes()) == failure
    assert digest(traj) == meta["trajectory_sha256"]


@pytest.mark.parametrize("error", [OSError("disk full"), KeyboardInterrupt()])
def test_partial_export_never_outlives_the_failed_writer(tmp_path, monkeypatch, error):
    source = capture(tmp_path / "source")
    out = tmp_path / "new"
    before = digest(source / "trajectory.hdf5")

    class Interrupted:
        @staticmethod
        def create(*args, root, **kwargs):
            root.mkdir()
            (root / "images").mkdir()
            (root / "images" / "frame.png").write_bytes(b"incomplete")
            raise error

    monkeypatch.setattr("sim2hand.export._loader", lambda: Interrupted)
    with pytest.raises(type(error)):
        export_lerobot(source, out, state_only=True, task="capture")
    assert list(tmp_path.iterdir()) == [source]
    assert digest(source / "trajectory.hdf5") == before


def test_fail_if_current_render_changed_during_inspection(tmp_path, monkeypatch):
    write_json(tmp_path / "render.json", dict(render_id="2" * 64))
    monkeypatch.setattr(
        "sim2hand.export.inspect", lambda _: dict(frames=10, render_id="1" * 64)
    )
    with pytest.raises(ValueError, match="render changed"):
        with _source(tmp_path, False):
            pytest.fail("the inspected render and the actual export must agree")


def test_cli_cache_setting_restored_on_reader_failure(tmp_path, monkeypatch):
    from sim2hand.export import _readback_cache

    original = tmp_path / "existing"
    cache = tmp_path / "cache"
    config = SimpleNamespace(HF_DATASETS_CACHE=original)
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(config=config))
    with _readback_cache(None):
        assert config.HF_DATASETS_CACHE == original
    with pytest.raises(OSError):
        with _readback_cache(cache):
            assert config.HF_DATASETS_CACHE == cache
            raise OSError("read error")
    assert config.HF_DATASETS_CACHE == original


def test_legacy_conversion_copies_one_reused_state_block_at_a_time(monkeypatch):
    from sim2hand.export import _legacy_arrays

    def blocks(*args):
        raw = np.zeros((2, 512), dtype=np.float64)
        for i in range(0, 6, 2):
            raw[:, 0] = np.arange(i, i + 2) / 20
            raw[:, 1:17] = i
            raw[:, 17:31] = -i
            yield i, raw[:, 1:17], raw[:, 17:31], raw[:, 0]

    monkeypatch.setattr("sim2hand.export.legacy_blocks", blocks)
    q, u, t = _legacy_arrays(None, "panda", 6)
    assert q.shape == (6, 16) and u.shape == (6, 14)
    assert q.dtype == u.dtype == np.float32
    np.testing.assert_array_equal(q[:, -1], [0, 0, 2, 2, 4, 4])
    np.testing.assert_array_equal(u[:, -1], -q[:, -1])
    np.testing.assert_array_equal(t, np.arange(6) / 20)
