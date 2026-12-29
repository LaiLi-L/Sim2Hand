"""MuJoCo world coordinates, sample alignment and presentation overlays."""

import csv
import json
import os

import h5py
import numpy as np
import pytest

from sim2hand.cli import main
from sim2hand.extract import _encoder
from sim2hand.mj import record, trace
from sim2hand.storage import digest

pytest.importorskip("mujoco")


def test_coordinates_match_every_sample_and_body_frame(tmp_path):
    src = tmp_path / "state"
    record(src, task="flight", record_hz=10)
    checksum = digest(src / "trajectory.hdf5")
    out = tmp_path / "path"
    assert main(["trace", str(src), "--body", "quadrotor", "--out", str(out)]) == 0
    info = json.loads((out / "trace.json").read_bytes())
    with (out / "path.csv").open(encoding="utf-8") as f:
        table = list(csv.DictReader(f))
    points = np.array([[float(row[c]) for c in ("x_m", "y_m", "z_m")] for row in table])
    with h5py.File(src / "trajectory.hdf5") as f:
        np.testing.assert_array_equal(points, f["samples/q"][:, :3])
        np.testing.assert_array_equal(
            [int(r["source"]) for r in table], f["samples/source"]
        )
    assert len(table) == info["samples"] == 50
    assert info["segment_distance_m"]["0"] == pytest.approx(
        np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    )
    assert trace(src, tmp_path / "offset", site="rear_left")["samples"] == 50
    for kwargs in (
        dict(site="typo"),
        dict(body="absent"),
        dict(body="quadrotor", site="front_left"),
        dict(body="quadrotor", segment=12),
        dict(body="quadrotor", camera="bad"),
        dict(body="quadrotor", camera="overview", tail=1000),
    ):
        with pytest.raises(ValueError):
            trace(src, tmp_path / "bad", **kwargs)
    assert not (tmp_path / "bad").exists()
    assert checksum == digest(src / "trajectory.hdf5")


@pytest.mark.skipif(
    os.getenv("S2H_TEST_GL") != "1",
    reason="Set S2H_TEST_GL=1 with OpenGL and FFmpeg",
)
def test_overlay_is_separate_from_the_recording(tmp_path):
    try:
        _encoder()
    except ValueError:
        pytest.skip("Install FFmpeg or the optional video extra")
    src, out = tmp_path / "orbit", tmp_path / "trace"
    record(src, task="orbit", record_hz=5, width=160)
    before = digest(src / "trajectory.hdf5")
    info = trace(src, out, body="ball", camera="board", tail=12)
    assert info["fps"] == 5 and info["samples"] == 25
    assert (out / "trace.mp4").stat().st_size > 1000
    assert before == digest(src / "trajectory.hdf5")
