"""Control rows, frame phase and split integrity without a simulator or image package."""

import argparse
import json
from zipfile import ZipFile

import h5py
import numpy as np
import pytest

from sim2hand.demo import cpu_demo
from sim2hand.extract import extract
from sim2hand.storage import digest
from sim2hand.windows import windows, add_arguments, run


@pytest.mark.parametrize(
    "indices",
    [
        [1, 1, 1],
        [1, 2, 3, 2, 3],
        [2, 14, 26, 14, 26, 38],
        [0, 3, 5, 3, 5, 32, 31, 58, 59, 31],
    ],
)
def test_hdf_window_gather_preserves_sparse_and_repeated_rows(
    tmp_path, monkeypatch, indices
):
    from sim2hand.windows import _hdf_rows

    table = np.arange(60 * 3, dtype=np.float32).reshape(-1, 3)
    monkeypatch.setattr("sim2hand.windows._CHUNK", 3 * table.strides[0])
    with h5py.File(tmp_path / "sparse.h5", "w") as f:
        source = f.create_dataset("observations", data=table, chunks=(5, 3))
        np.testing.assert_array_equal(
            _hdf_rows(source, np.array(indices)), table[indices]
        )


def flat(n=16):
    obs = np.arange((n + 1) * 2, dtype=np.float32).reshape(-1, 2)
    return dict(
        episode=np.repeat([0, 3], n // 2),
        step=np.tile(np.arange(n // 2), 2),
        terminated=np.zeros(n, bool),
        truncated=np.zeros(n, bool),
        observation=obs[:-1],
        next_observation=obs[1:].copy(),
        action=np.arange(n, dtype=np.float64)[:, None],
    )


def test_whole_episode_lists_and_stable_percentage(tmp_path):
    from sim2hand.windows import evaluation_ids, parse_holdout

    path = tmp_path / "transitions.npz"
    data = flat(96)
    data.update(
        episode=np.repeat([2, 5, 7, 13, 17, 29], 16), step=np.tile(np.arange(16), 6)
    )
    np.savez(path, **data)
    assert parse_holdout(" 7， 2 ") == "2,7"
    assert parse_holdout("05") == 5
    cases = [("7,2", 2), ("1%", 1), ("25%", 2), ("50%", 3), ("99%", 5)]
    for i, (spec, count) in enumerate(cases):
        out = tmp_path / str(i)
        info = windows(path, holdout=spec, out=out)
        selected = info["evaluation_episodes"]
        assert len(selected) == count
        ids = [e["id"] for e in info["episodes"]]
        assert selected == evaluation_ids(parse_holdout(spec), reversed(ids))
        if i == 0:
            assert selected == [2, 7]
        assert info["evaluation"] == 7 * count and info["train"] == 7 * (6 - count)
        replay = windows(path, holdout=",".join(map(str, selected)))
        assert selected == replay["evaluation_episodes"]
        with np.load(out / "windows.npz", allow_pickle=False) as w:
            test = w["is_eval"]
            assert set(w["episode"][test]) == set(selected)
            assert set(w["episode"][~test]).isdisjoint(selected)
            for key in ("observation_row", "action_row"):
                np.testing.assert_array_equal(
                    np.isin(data["episode"][w[key]], selected),
                    np.broadcast_to(test[:, None], w[key].shape),
                )
    for spec in (
        "",
        "0%",
        "100%",
        "0.5%",
        "2,2",
        "2,3",
        "2,",
        "2,5,7,13,17,29",
        "9" * 21,
    ):
        with pytest.raises(ValueError):
            windows(path, holdout=spec)


def test_preview_then_write_causal_windows(tmp_path, capsys):
    path = tmp_path / "transitions.npz"
    source = flat()
    np.savez_compressed(path, **source)
    output = tmp_path / "训练 数据"
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    args = [str(path), "--history", "2", "--horizon", "3", "--holdout", "3", "--json"]
    assert run(parser.parse_args(args)) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["train"] == report["evaluation"] == 5 and report["files"] == []
    assert sorted(tmp_path.iterdir()) == [path]
    assert run(parser.parse_args([*args, "--out", str(output)])) == 0
    saved = json.loads(capsys.readouterr().out)
    assert saved == json.loads((output / "windows.json").read_text())
    assert saved["sha256"] == digest(output / "windows.npz")
    assert saved["source"]["sha256"] == digest(path)
    assert str(tmp_path) not in json.dumps(saved, ensure_ascii=False)
    with np.load(output / "windows.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["is_eval"], data["episode"] == 3)
        assert data["observation"].dtype == source["observation"].dtype
        assert data["observation"].shape == (10, 2, 2)
        assert data["action"].shape == (10, 3, 1)
        assert np.all(data["observation_frame"] == -1)
        assert np.all(data["action_frame"] == -1)
        np.testing.assert_array_equal(
            data["observation_row"][:, -1], data["action_row"][:, 0]
        )
        for key in ("observation", "action"):
            rows = data[key + "_row"]
            np.testing.assert_array_equal(data[key], source[key][rows])
            assert (source["episode"][rows] == data["episode"][:, None]).all()
            assert np.all(np.diff(rows, axis=1) == 1)
            assert not set(rows[data["is_eval"]].ravel()) & set(
                rows[~data["is_eval"]].ravel()
            )
    with pytest.raises(ValueError, match="new output"):
        windows(path, out=output)
    assert saved["sha256"] == digest(output / "windows.npz")


@pytest.mark.parametrize(
    "boundary", ["terminated", "truncated", "step", "next_observation", "seed"]
)
def test_breaks_within_one_id(tmp_path, boundary):
    data = flat()
    data["episode"][:] = 0
    data["step"] = np.arange(16)
    data["seed"] = np.ones(16, int)
    if boundary in ("step", "seed"):
        data[boundary][6:] += 1
    else:
        data[boundary][5] = True
    path = tmp_path / "input.npz"
    np.savez(path, **data)
    info = windows(path, history=2, horizon=3, out=tmp_path / "batch")
    assert info["train"] == 10 and info["evaluation"] == 0
    with np.load(tmp_path / "batch/windows.npz") as batch:
        rows = np.hstack([batch["observation_row"], batch["action_row"]])
        assert ((rows.max(axis=1) < 6) | (rows.min(axis=1) >= 6)).all()
    with pytest.raises(ValueError, match="both splits"):
        windows(path, history=1, horizon=1, holdout=0)


@pytest.mark.parametrize("source", ["state", "trajectory.npz"])
def test_sparse_frame_rows_use_only_previous_post_state(tmp_path, source, monkeypatch):
    root = cpu_demo(tmp_path / "state", steps=30)
    extract(root, tmp_path / "tables")
    path = root if source == "state" else tmp_path / "tables/trajectory.npz"
    monkeypatch.setattr("sim2hand.windows._CHUNK", 100)
    info = windows(path, history=2, horizon=3, out=tmp_path / "set")
    assert info["train"] == 27 and info["frame_rows"] == 10
    with (
        h5py.File(root / "trajectory.hdf5") as f,
        np.load(tmp_path / "set/windows.npz") as batch,
    ):
        obs, actions = batch["observation_row"], batch["action_row"]
        np.testing.assert_array_equal(batch["observation"], f["commands/pre_q"][:][obs])
        np.testing.assert_array_equal(batch["action"], f["commands/action"][:][actions])
        frames = np.full(30, -1)
        frames[f["samples/source"][:]] = np.arange(10)
        np.testing.assert_array_equal(
            batch["observation_frame"], np.r_[-1, frames[:-1]][obs]
        )
        np.testing.assert_array_equal(batch["action_frame"], frames[actions])
    with pytest.raises(ValueError, match="phase mismatch"):
        windows(root / "counterexample")
    with pytest.raises(ValueError, match="outside the recording"):
        windows(root, out=root / "export")


def test_explicit_cross_file_frame_match_and_phase(tmp_path):
    root = cpu_demo(tmp_path / "state", steps=16)
    path = tmp_path / "transitions.npz"
    demo = flat()
    demo["episode"][:] = 0
    demo["step"] = np.arange(16)
    with h5py.File(root / "trajectory.hdf5") as f:
        demo["action"] = f["commands/action"][:]
    np.savez(path, **demo)
    windows(path, frames=root, history=1, horizon=1, out=tmp_path / "batch")
    with np.load(tmp_path / "batch/windows.npz") as batch:
        assert batch["observation_frame"][3, 0] == 0
        assert batch["action_frame"][3, 0] == -1
        assert batch["action_frame"][2, 0] == 0
    for key in ("episode", "step", "action"):
        bad = demo[key].copy()
        bad[0] += 1
        np.savez(path, **{**demo, key: bad})
        with pytest.raises(ValueError, match="does not match"):
            windows(path, frames=root)
    extract(root, tmp_path / "export")
    with np.load(tmp_path / "export/trajectory.npz") as table:
        values = dict(table)
    values["samples_q"][0, 0] += 1
    np.savez(path, **values)
    with pytest.raises(ValueError, match="phase mismatch"):
        windows(path)


def test_drop_unobserved_ticks_even_for_one_row(tmp_path):
    root = cpu_demo(tmp_path / "state", steps=16)
    extract(root, tmp_path / "export")
    with np.load(tmp_path / "export/trajectory.npz") as table:
        values = dict(table)
    values["commands_begin_tick"][6] -= 1
    path = tmp_path / "jump.npz"
    np.savez(path, **values)
    assert windows(path, history=1, horizon=1)["train"] == 15
    assert windows(path, history=2, horizon=2)["train"] == 11


@pytest.mark.parametrize("end", ["done", "step_type"])
def test_single_episode_initial_observation(tmp_path, end):
    path = tmp_path / "suite.npz"
    cols = {
        "obs_z": np.arange(11),
        "obs_a": np.arange(22).reshape(11, 2),
        "action": np.ones((10, 1)),
    }
    cols[end] = np.arange(10) == 9 if end == "done" else np.array([0] + [1] * 9 + [2])
    np.savez(path, **cols)
    info = windows(path, out=tmp_path / "batch")
    assert info["source"]["features"] == {"obs_a": 2, "obs_z": 1}
    with np.load(tmp_path / "batch/windows.npz") as batch:
        np.testing.assert_array_equal(batch["observation"][0, :, 2], [0, 1, 2])
    cols[end][4] = True if end == "done" else 0
    np.savez(path, **cols)
    with pytest.raises(ValueError, match="single"):
        windows(path)


def test_invalid_inputs_cannot_publish(tmp_path):
    path = tmp_path / "input.npz"
    output = tmp_path / "invalid"
    for key, x in (
        ("observation", np.array([None], dtype=object)),
        ("action", np.full((16, 2), np.inf)),
        ("next_observation", np.full((16, 2), np.nan)),
        ("episode", np.full(16, -1, np.int64)),
        ("step", np.full(16, 2**63, np.uint64)),
        ("terminated", np.zeros(16, int)),
    ):
        np.savez(path, **{**flat(), key: x})
        with pytest.raises(ValueError):
            windows(path, out=output)
    with ZipFile(path, "w") as z:
        with z.open("action.npy", "w") as f:
            np.lib.format.write_array_header_2_0(
                f, dict(shape=(2**40, 2), descr="<f8", fortran_order=False)
            )
    with pytest.raises(ValueError, match="length"):
        windows(path, out=output)
    np.savez(path, **flat())
    for args in (
        dict(history=False),
        dict(horizon=-1),
        dict(history=10**30),
        dict(holdout=True),
        dict(holdout=12),
        dict(holdout=-1),
    ):
        with pytest.raises(ValueError):
            windows(path, out=output, **args)
    assert not output.exists()


def test_uneven_episodes_and_unsigned_rollover(tmp_path):
    path = tmp_path / "transitions.npz"
    data = flat()
    data["episode"] = np.repeat(np.array([7, 10, 20], np.uint64), [2, 6, 8])
    data["step"] = np.arange(16, dtype=np.uint8)
    np.savez(path, **data)
    info = windows(path, history=2, horizon=3, holdout=20)
    assert [x["windows"] for x in info["episodes"]] == [0, 3, 5]
    assert (info["train"], info["evaluation"]) == (3, 5)
    with pytest.raises(ValueError, match="both splits"):
        windows(path, history=2, horizon=3, holdout=7)
    data["step"][8:] = [252, 253, 254, 255, 0, 1, 2, 3]
    np.savez(path, **data)
    info = windows(path, history=2, horizon=3, holdout=20)
    assert info["evaluation"] == 2


def test_interruption_and_dangling_output_leave_no_partial_result(
    tmp_path, monkeypatch
):
    path = tmp_path / "transitions.npz"
    np.savez(path, **flat())
    output = tmp_path / "train"

    def fail(file, info):
        assert (file.parent / "windows.npz").is_file()
        raise OSError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr("sim2hand.windows.write_json", fail)
        with pytest.raises(OSError, match="interrupted"):
            windows(path, history=2, horizon=3, out=output)
    assert list(tmp_path.iterdir()) == [path]
    target = tmp_path / "missing"
    try:
        output.symlink_to(target, target_is_directory=True)
    except OSError:
        # A Windows account may lack symlink creation rights.
        real = type(path).is_symlink
        monkeypatch.setattr(type(path), "is_symlink", lambda p: p == output or real(p))
    with pytest.raises(ValueError, match="new output"):
        windows(path, history=2, horizon=3, out=output)
    assert not target.exists()


def test_negative_sample_indices_never_wrap_and_cannot_pair(tmp_path):
    root = cpu_demo(tmp_path / "state", steps=16)
    extract(root, tmp_path / "export")
    with np.load(tmp_path / "export/trajectory.npz") as table:
        data = dict(table)
    path = tmp_path / "jump.npz"
    for index in (-1, 16):
        data["samples_source"][0] = index
        np.savez(path, **data)
        with pytest.raises(ValueError, match="sample"):
            windows(path)
