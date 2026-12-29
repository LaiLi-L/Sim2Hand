"""Exercise normalized joint, Cartesian and mocap-only Gymnasium-Robotics tasks."""

import json
import os
from pathlib import Path
import runpy

import h5py
import numpy as np
import pytest

from sim2hand.adapters.gymnasium import record_env
from sim2hand.episode import inspect_episode, metadata
from sim2hand.mj import replay
from sim2hand.mj.models import fingerprint


pytest.importorskip("mujoco")
gym = pytest.importorskip("gymnasium")
pytest.importorskip("gymnasium_robotics", minversion="1.4.3")
example = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "examples/mujoco/robotics.py")
)


@pytest.mark.parametrize("task", example["TASKS"])
def test_robotics_capture_and_independent_replay(tmp_path, task):
    out = tmp_path / "run"
    result = example["run"](task, out, images=False)
    assert result["controls"] == result["samples"] == 100
    assert result["record_hz"] == 25
    assert result["max_abs_qpos_error"] < 1e-10
    assert [ep["seed"] for ep in result["episodes"]] == [1, 2]
    assert result["reached"] == all(row["reached"] for row in result["episodes"])
    assert json.loads((out / "result.json").read_bytes()) == result
    assert (out / "report.html").is_file()
    path = out / "state"
    scene = metadata(path)["scene"]
    assert scene["controller"] == "gymnasium.step"
    restored = replay(path, tmp_path / "restored", mode="state")["result"]
    assert restored["passed"] and restored["samples"] == 100
    count = 20 if task == "HandReach-v3" else 4
    assert len(scene["action_names"]) == count
    with (
        np.load(out / "transitions.npz", allow_pickle=False) as t,
        h5py.File(path / "trajectory.hdf5") as f,
    ):
        assert t["action"].shape == (100, count)
        np.testing.assert_array_equal(t["action"], f["commands/action"][:])
        np.testing.assert_array_equal(t["episode"], np.arange(100) // 50)
        np.testing.assert_array_equal(t["step"], np.arange(100) % 50)
        np.testing.assert_array_equal(t["truncated"], t["step"] == 49)
        assert not t["terminated"].any()
        for key in example["GOALS"]:
            np.testing.assert_array_equal(
                t[key][t["step"] != 0], t[f"next_{key}"][~t["truncated"]]
            )
        distances = np.linalg.norm(
            t["next_achieved_goal"] - t["next_desired_goal"], axis=1
        )
        for i, episode in enumerate(result["episodes"]):
            assert episode["distance_m"] == pytest.approx(distances[49 + 50 * i])
            assert episode["reached"] == t["is_success"][49 + 50 * i]
        if task in ("FetchPickAndPlace-v4", "FetchReach-v4"):
            assert result["reached"]
            if task == "FetchPickAndPlace-v4":
                assert np.ptp(t["next_achieved_goal"][:, 2]) > 0.1


def test_zero_actuator_env_needs_explicit_action_names_and_unchanged_model(tmp_path):
    with gym.make("FetchPush-v4") as env:
        base = env.unwrapped
        path = tmp_path / "push"
        original = fingerprint(base.model)
        assert base.model.nu == 0 and base.model.nmocap
        with pytest.raises(ValueError, match="action_names"):
            with record_env(env, path):
                pytest.fail("A Cartesian action cannot be written to data.ctrl")
        with record_env(
            env, path, action_names=("x", "y", "z", "grip"), record_hz=5
        ) as logged:
            logged.reset(seed=7)
            for _ in range(10):
                logged.step(np.array([0.2, 0.1, 0, 0], np.float32))
        assert original == fingerprint(base.model)
        assert inspect_episode(path)["controls"] == 10
        assert (
            replay(path, tmp_path / "check", mode="state", model=base.model)["result"][
                "samples"
            ]
            == 2
        )
        with pytest.raises(ValueError, match="data.ctrl"):
            replay(path, tmp_path / "wrong", model=base.model)


@pytest.mark.skipif(
    os.getenv("S2H_TEST_GL") != "1", reason="Needs an offscreen context"
)
@pytest.mark.parametrize("task", ["FetchPickAndPlace-v4", "HandReach-v3"])
def test_robotics_rgb_views(tmp_path, task):
    out = tmp_path / "run"
    result = example["run"](task, out, episodes=1, width=160)
    assert result["images"] == 100
    assert inspect_episode(out / "rgb")["decoded"] == 100
