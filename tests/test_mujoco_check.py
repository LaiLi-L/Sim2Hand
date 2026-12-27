"""Reject incorrect clock, command and observation claims without a physics engine."""

from pathlib import Path
import runpy

import numpy as np
import pytest

compare = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "tools/check_panda_host.py")
)["compare"]


@pytest.fixture
def paired():
    rows = np.zeros((3, 120, 75))
    t = np.arange(120)
    rows[:, :, 0] = t
    rows[:, :, 1] = 25 * (t + 1)
    rows[:, :, 2] = (t + 1) / 20
    rows[:, :, 3] = 0.05
    rows[:, :, 10] = -0.05
    rows[:, :, 17] = 0.001 * t
    rows[:, :, 25] = -0.001 * t
    rows[:, :, 36::7] = 1
    return rows


def test_both_arms_must_move(paired):
    result = compare(paired)
    assert result["physical_steps"] == 3000
    assert result["controls"] == result["samples"] == 120
    assert result["max_q_error"] == result["max_object_component_error"] == 0
    paired[:, :, 25] = 0
    paired[:, :, 32] = np.linspace(0, 0.08, 120)
    with pytest.raises(ValueError, match="arms did not move"):
        compare(paired)


@pytest.mark.parametrize(
    "runs, column, error",
    [
        (slice(None), 0, "clock"),  # missing control in all three streams
        (slice(None), 1, "clock"),  # incorrect physical substep count
        (slice(None), 2, "clock"),  # discontinuous simulation time
        (0, 3, "command"),  # host command differs from recording
        (2, 33, "observation"),  # HDF5 and attached trace disagree
        (0, 25, "physics"),  # attached and bare arms diverge
        (0, 68, "physics"),  # sixth object diverges
        (slice(None), 71, "quaternions"),
    ],
)
def test_corrupt_trace_is_rejected(paired, runs, column, error):
    paired[runs, 30, column] += 0.01
    with pytest.raises(ValueError, match=error):
        compare(paired)
