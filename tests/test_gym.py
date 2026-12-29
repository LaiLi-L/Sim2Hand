"""Optional Gymnasium integration with real MuJoCo models and reset boundaries."""

import json
import os
from pathlib import Path
import runpy

import h5py
import numpy as np
import pytest

from sim2hand.adapters.gymnasium import record_env
from sim2hand.episode import inspect_episode, metadata
from sim2hand.mj import replay, trace
from sim2hand.mj.models import fingerprint

pytest.importorskip("mujoco")
gym = pytest.importorskip("gymnasium")
pytest.importorskip("imageio")
example = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "examples/mujoco/gym_tasks.py")
)


@pytest.mark.parametrize("task", example["TASKS"])
def test_wrapper_preserves_every_transition_and_reset(tmp_path, task):
    run = example["run"](task, tmp_path / "run", images=False)
    assert run["reached"] and run["max_abs_qpos_error"] < 1e-10
    episodes, steps, _ = example["TASKS"][task]
    assert run["controls"] == episodes * steps
    path = tmp_path / "run/state"
    with gym.make(task) as bare:
        base = bare.unwrapped
        policy = example["policy"](task, base)
        expected, goals = example["rollout"](bare, task, policy, 1)
        assert goals == run["episodes"]
        with np.load(tmp_path / "run/transitions.npz", allow_pickle=False) as saved:
            assert set(saved.files) == expected.keys()
            for column, values in expected.items():
                np.testing.assert_array_equal(saved[column], values)
        with h5py.File(path / "trajectory.hdf5") as f:
            np.testing.assert_array_equal(f["commands/segment"], expected["episode"])
            np.testing.assert_array_equal(f["commands/control_id"], expected["step"])
            np.testing.assert_array_equal(f["commands/action"], expected["action"])
            np.testing.assert_array_equal(f["final/q"][-1], base.data.qpos)
            assert len(f["initial/q"]) == episodes
        if task == "Reacher-v5":
            all_segments = trace(
                path, tmp_path / "motion", body="fingertip", model=base.model
            )
            assert len(all_segments["segment_distance_m"]) == 4
            solo = trace(
                path, tmp_path / "part", body="fingertip", model=base.model, segment=2
            )
            assert (
                solo["samples"] == 50
                and solo["segment_distance_m"]["2"]
                == all_segments["segment_distance_m"]["2"]
            )
            with pytest.raises(ValueError, match="one --segment"):
                trace(
                    path,
                    tmp_path / "mixed",
                    body="fingertip",
                    model=base.model,
                    camera="top",
                )
        assert replay(path, tmp_path / "from-xml", model=base.fullpath)["result"][
            "passed"
        ]
    assert (tmp_path / "run/report.html").is_file()


def test_recorder_is_lazy_and_does_not_own_host_lifetime(tmp_path):
    path = tmp_path / "rollout"
    with gym.make("Reacher-v5", max_episode_steps=2) as env:
        base = env.unwrapped
        original = fingerprint(base.model)
        with record_env(env, path) as logged:
            with pytest.raises(RuntimeError, match="reset"):
                logged.step(np.zeros(2))
            logged.reset(seed=10)
            logged.reset(seed=11)
            assert not path.exists()
            with pytest.raises(ValueError, match="finite"):
                logged.step([np.nan, 0])
            for _ in range(2):
                logged.step([0.1, 0.2])
            with pytest.raises(RuntimeError, match="reset"):
                logged.step([0.1, 0.2])
            logged.reset(seed=12)
            logged.step([0, 0])
        with pytest.raises(RuntimeError, match="ended"):
            logged.reset()
        assert original == fingerprint(base.model)
        env.step(np.zeros(2))
        assert inspect_episode(path)["controls"] == 3
        assert replay(path, tmp_path / "verified", model=base.model)["segments"] == 2


def test_reject_action_changes_without_publishing_an_incorrect_recording(tmp_path):
    class Scale(gym.ActionWrapper):
        def action(self, action):
            return action * 0.5

    with gym.make("Reacher-v5") as base:
        with pytest.raises(ValueError, match="Action changed"):
            with record_env(Scale(base), tmp_path / "bad") as logged:
                logged.reset(seed=10)
                logged.step(np.ones(2))
        assert not (tmp_path / "bad/trajectory.hdf5").exists()
        with record_env(base, tmp_path / "ok") as logged:
            user = Scale(logged)
            user.reset(seed=10)
            user.step(np.ones(2))
        with h5py.File(tmp_path / "ok/trajectory.hdf5") as f:
            np.testing.assert_array_equal(f["commands/action"][0], [0.5, 0.5])
        with pytest.raises(ValueError, match="recording rate"):
            with record_env(base, tmp_path / "rate", record_hz=51):
                pytest.fail("Cannot collect more than one sample per control")
    with (
        gym.make("CartPole-v1") as env,
        pytest.raises(ValueError, match="single MuJoCo"),
    ):
        with record_env(env, tmp_path / "other"):
            pytest.fail("Expected a native MuJoCo environment")


def test_host_actions_preserve_raw_inputs_and_disable_direct_actuator_replay(tmp_path):
    class Scale(gym.ActionWrapper):
        def action(self, action):
            return action * 0.25

    path = tmp_path / "host"
    with gym.make("Reacher-v5") as env:
        scaled = Scale(env)
        for invalid in ("xy", [], ["a"], ["a", "a"], ["x", " "], ["x", 1]):
            with pytest.raises(ValueError, match="unique name"):
                with record_env(scaled, path, action_names=invalid):
                    pytest.fail("Need one label per action")
        names = ["shoulder", "elbow"]
        with record_env(scaled, path, action_names=names) as logged:
            names.clear()
            logged.reset(seed=1)
            with pytest.raises(ValueError, match="finite"):
                logged.step([np.inf, 0])
            for _ in range(3):
                logged.step(np.array([0.8, -0.4]))
        scene = metadata(path)["scene"]
        assert scene["controller"] == "gymnasium.step"
        assert scene["action_names"] == ["shoulder", "elbow"]
        with h5py.File(path / "trajectory.hdf5") as f:
            np.testing.assert_array_equal(f["commands/action"][:], [[0.8, -0.4]] * 3)
        np.testing.assert_array_equal(env.unwrapped.data.ctrl, [0.2, -0.1])
        with pytest.raises(ValueError, match="data.ctrl"):
            replay(path, tmp_path / "actions", model=env.unwrapped.model)
        check = replay(
            path, tmp_path / "states", model=env.unwrapped.model, mode="state"
        )
        assert check["result"]["samples"] == 3


@pytest.mark.skipif(
    os.getenv("S2H_TEST_GL") != "1",
    reason="Set S2H_TEST_GL=1 with an offscreen context",
)
def test_gym_views_are_synchronized_and_segmented(tmp_path):
    result = example["run"]("Reacher-v5", tmp_path / "reach", width=160)
    assert result["images"] == 400
    assert inspect_episode(tmp_path / "reach/rgb")["decoded"] == 400
    assert json.loads((tmp_path / "reach/result.json").read_bytes()) == result
