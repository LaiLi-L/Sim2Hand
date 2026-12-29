"""Dual-arm placement with a shared grasp and a stable stack."""

import h5py
import numpy as np

from ..adapters.isaac import handover as arm
from ..adapters.isaac.desk import smooth
from ..episode import inspect_episode


def targets(k):
    """Send the second bar to the top of the first after the handover."""
    left, (point, gap) = arm.motion(k)
    t = (k - arm.PER_PASS) / 60
    # Translate the right arm's placement path while the part is above the table.
    if 6.53 < t < 10:
        point = point.copy()
        transfer = smooth(t, 6.53, 7.6) - smooth(t, 9.71, 10.0)
        lowered = smooth(t, 7.6, 8.48) - smooth(t, 8.99, 9.71)
        point[:2] += transfer * (arm.TARGET[0] - arm.TARGET[1])
        point[2] += lowered * (arm.SIZE[2] + 0.0005)
    return arm.arm_targets(0, *left) + arm.arm_targets(1, point, gap)


def check(source):
    """Check both transfers, release and final stack geometry after settling."""
    report = inspect_episode(source)
    if report["profile"] != arm.PROFILE or report["controls"] != arm.DEMO_STEPS:
        raise ValueError("Select a full two-pass Panda recording")
    with h5py.File(source / "trajectory.hdf5", "r") as f:
        xyz = f["samples/objects"][:, :, :3]
        contact = f["commands/events"][:].reshape(-1, 2, 5).astype(bool)
        time = f["samples/time"][:]
    goal = np.array([[*arm.TARGET[0], arm.Z], [*arm.TARGET[0], arm.Z + arm.SIZE[2]]])
    error = np.linalg.norm(xyz[-1] - goal, axis=1)
    tail = xyz[time >= time[-1] - 0.55]
    stable = len(tail) > 1 and np.ptp(tail, axis=0).max() < 0.001
    released = not contact[-60:, :, :4].any()
    overlap = contact[:, :, :4].all(axis=2).sum(axis=0)
    passed = stable and released and (overlap >= 6).all() and error.max() < 0.004
    return dict(
        passed=bool(passed),
        center_error_m=error.tolist(),
        shared_grasp_ticks=overlap.tolist(),
        stable=bool(stable),
        released=bool(released),
    )
