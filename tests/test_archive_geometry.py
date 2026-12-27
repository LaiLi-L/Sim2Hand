"""Synthetic controls for the scene-specific analysis tool, without legacy inputs."""

from pathlib import Path
import runpy

import numpy as np
import pytest

geo = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "tools/check_cobot_geometry.py")
)


def test_pose_and_image_conventions():
    pose = np.array([0, 0, 0, 1, 0, 0, 0.0])
    k = np.array([[100, 0, 50], [0, 200, 130], [0, 0, 1.0]])
    cube = np.array([[0, 0.05, -1.025, 1, 0, 0, 0.0]])
    x, y = geo["project"](cube, pose, k)[0]
    assert abs(x - 50) == pytest.approx(2.5)
    assert y == pytest.approx(115)
    cube[0, 2] = 1
    with pytest.raises(ValueError, match="behind camera"):
        geo["project"](cube, pose, k)

    image = np.zeros((240, 320, 3), np.uint8)
    image[81, 0:3] = [2, 250, 243]  # unsigned subtraction must not pass
    image[83, 105:] = [110, 98, 71]  # outside the fixed region
    image[86, 42:44] = [110, 98, 71]
    image[115:120, 21:50] = [110, 98, 71]
    assert geo["edges"](image) == (115.5, 86.5, 115.5, 115.5)
    assert np.isnan(geo["edges"](np.zeros_like(image))).all()


@pytest.mark.parametrize("lag", [-1, 0, 1])
def test_known_shift_and_missing_coverage(lag):
    y = 140 + np.sin(np.arange(56) * 0.43) * 15
    x = np.full(len(y), 44)
    moving, _ = geo["support"](np.column_stack((x, y)))
    seen = geo["shifted"](y, lag)
    result = geo["score"](y, seen, moving)
    assert result["shift"] == lag
    assert result["scores"][str(lag)]["mae"] == 0
    if lag:
        assert np.isnan(seen[0 if lag > 0 else -1])
    seen[5:42] = np.nan
    result = geo["score"](y, seen, moving)
    assert result["shift"] is None and result["common"] < result["selected"] * 0.8
    assert len({s["n"] for s in result["scores"].values()}) == 1


def test_motion_and_pose_gates():
    flat = np.tile([61, 115.5], (32, 1))
    moving, static = geo["support"](flat)
    assert len(moving) == 0 and len(static) == 28
    assert geo["score"](flat[:, 1], flat[:, 1], moving)["shift"] is None
    assert geo["score"](flat[:, 1], flat[:, 1], static)["shift"] is None
    ref = {"robot_root_pose": np.zeros((32, 7)), "qpos": np.zeros((32, 14))}
    obs = {key: value.copy() for key, value in ref.items()}
    obs["qpos"][:, 2] = 0.7
    geo["check_pose"](obs, ref)
    obs["qpos"][12, 8] = 0.002
    with pytest.raises(ValueError, match="Right arm"):
        geo["check_pose"](obs, ref)
    obs["qpos"][12, 8] = 0
    obs["robot_root_pose"][25, 1] = 0.0002
    with pytest.raises(ValueError, match="Robot root"):
        geo["check_pose"](obs, ref)
