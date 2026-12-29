"""Causal camera inputs across downsampling, interruptions and resets."""

from copy import deepcopy

import numpy as np
import pytest

from sim2hand import workbench
from sim2hand.demo import cpu_demo
from sim2hand.extract import extract
from sim2hand.windows import _centers, windows
from test_windows import flat


def test_sparse_history_never_reads_future_commands(tmp_path, monkeypatch):
    state = cpu_demo(tmp_path / "state", steps=30)
    extract(state, tmp_path / "data")
    monkeypatch.setattr("sim2hand.windows._CHUNK", 63)
    out = tmp_path / "learn"
    info = windows(state, image_history=True, history=2, horizon=3, out=out)
    assert info["train"] == 8 and info["image_history"]
    with (
        np.load(out / "windows.npz") as w,
        np.load(tmp_path / "data/trajectory.npz") as src,
    ):
        assert w["observation_row"][0].tolist() == [3, 6]
        assert w["observation_row"][-1].tolist() == [24, 27]
        np.testing.assert_array_equal(w["observation_frame"][:, 0], np.arange(8))
        np.testing.assert_array_equal(w["observation_frame"][:, 1], np.arange(8) + 1)
        np.testing.assert_array_equal(
            w["action_row"][:, 0], w["observation_row"][:, -1]
        )
        np.testing.assert_array_equal(
            w["observation"], src["samples_q"][w["observation_frame"]]
        )
        np.testing.assert_array_equal(
            w["action"], src["commands_action"][w["action_row"]]
        )
    recipe = dict(
        schema=workbench.SCHEMA,
        operation="windows",
        source="data/trajectory.npz",
        image_history=True,
        history=2,
        horizon=3,
    )
    p = workbench.plan(recipe, tmp_path)
    assert (
        "--image-history"
        in workbench.terminal_command(p, tmp_path, powershell=False)["command"]
    )
    assert workbench.execute(recipe, tmp_path)["tool"]["train"] == 8
    with pytest.raises(ValueError):
        windows(state, image_history=1)
    with pytest.raises(ValueError, match="frame window"):
        windows(state, history=10, horizon=1, image_history=True)


def test_images_require_a_verified_frame_source(tmp_path):
    transitions = tmp_path / "transitions.npz"
    np.savez(transitions, **flat(28))
    with pytest.raises(ValueError, match="--frames"):
        windows(transitions, image_history=True)


def test_sample_history_respects_resets_and_unsampled_gaps():
    from types import SimpleNamespace

    d = SimpleNamespace(
        step=np.arange(21),
        valid=np.ones(21, bool),
        edges=np.ones(20, bool),
        samples=np.array([1, 4, 7, 10, 13, 16, 19]),
    )
    d.edges[9] = False
    assert _centers(deepcopy(d), 2, 2, True).tolist() == [5, 8, 14, 17]
    d.valid[6] = False
    assert _centers(deepcopy(d), 2, 2, True).tolist() == [14, 17]
    d.valid[14] = False
    with pytest.raises(ValueError, match="frame window"):
        _centers(d, 2, 2, True)
