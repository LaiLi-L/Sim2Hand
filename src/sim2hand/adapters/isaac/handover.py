"""Deterministic dual Panda handover. Only arm targets are scripted.

Coordinates are metres. Frame X runs from the left arm to the right arm.
Both hands point down with jaws closing along Y. The return passes in a
60-second run reverse the roles and use the same two unfixed workpieces.
"""

import math
import numpy as np

from .desk import smooth

PROFILE = "panda_handover_1"
PER_PASS = 600
DEMO_STEPS = 2 * PER_PASS
BASE = np.array([[-0.64, 0.03, 0.008], [0.64, 0.03, 0.008]])
SIZE = (0.230, 0.044, 0.044)
PAD = 0.103
HOLD = 0.081
OPEN = 0.039
CLOSED = 0.016
Z = SIZE[2] / 2
LIFT = 0.159
SOURCE = np.array([[-0.171, 0.117], [-0.171, -0.117]])
TARGET = np.array([[0.171, -0.117], [0.171, 0.117]])
PARK = np.array([[-0.194, 0.005, 0.251], [0.194, 0.005, 0.251]])
JOINTS = [f"panda_joint{i}" for i in range(1, 8)] + [
    "panda_finger_joint1",
    "panda_finger_joint2",
]
PARTS = ["Amber", "Teal"]
UNITS = (["rad"] * 7 + ["m", "m"]) * 2
CONTACTS = ["L1", "L2", "R1", "R2", "table"]
EVENT_NAMES = [f"step{s}/{p}/{c}" for s in (1, 2) for p in PARTS for c in CONTACTS]
MOUNTS = ["left_tool", "right_tool"]


def arm_targets(index, point, gap):
    """Closed-form elbow-up branch for the stock Panda with q3=q5=0.

    Work in the vertical plane containing the shoulder and the desired
    flange. Account for both elbow offsets, the wrist and the hand.
    """
    x, y, z = point - BASE[index]
    sign = 1 if index == 0 else -1
    yaw = math.atan2(sign * y, sign * x)
    r = math.hypot(x, y) - 0.088
    h = z + PAD + 0.107 - 0.333
    a, b = math.hypot(0.316, 0.0825), math.hypot(0.384, 0.0825)
    alpha, beta = math.atan2(0.0825, 0.316), math.atan2(0.0825, 0.384)
    bend = math.acos((r * r + h * h - a * a - b * b) / (2 * a * b))
    shoulder = (
        math.atan2(r, h)
        - math.atan2(b * math.sin(bend), a + b * math.cos(bend))
        - alpha
    )
    elbow = -bend - alpha - beta
    return [
        yaw,
        shoulder,
        0.0,
        elbow,
        0.0,
        shoulder - elbow,
        yaw + math.pi / 4,
        gap,
        gap,
    ]


def transfer(index):
    part = index % 2
    giver = (index // 2) % 2
    src, dst = (TARGET, SOURCE) if giver else (SOURCE, TARGET)
    return part, giver, src[part], dst[part]


def _move(t, path):
    for (t0, a), (t1, b) in zip(path, path[1:]):
        if t <= t1:
            return a + smooth(t, t0, t1) * (b - a)
    return path[-1][1]


def motion(k, diagnostic=False):
    """Tool-centre waypoints and finger half-openings at a control boundary."""
    if diagnostic:
        return [
            (
                p + np.array([0, 0.09 * smooth(k / 60, a, a + 0.9), 0]),
                OPEN - 0.018 * (smooth(k / 60, 9.3, 9.7) - smooth(k / 60, 9.8, 10.2)),
            )
            for p, a in zip(PARK, (0.25, 10.4))
        ]
    i, tick = divmod(k, PER_PASS)
    _, giver, src, dst = transfer(i)
    t = tick / 60
    targets = []
    for arm, park in enumerate(PARK):
        shift = np.array([(2 * arm - 1) * HOLD, 0.0, 0.0])
        meet = np.array([0.0, 0.0, LIFT]) + shift
        above = meet + np.array([0, 0, 0.101])
        if arm == giver:
            down = np.array([*src, Z]) + shift
            up = down + np.array([0, 0, LIFT - Z])
            path = [
                (0, park),
                (0.92, up),
                (1.88, down),
                (2.54, down),
                (3.46, up),
                (4.51, meet),
                (5.93, meet),
                (6.71, above),
                (7.65, park),
            ]
            close = smooth(t, 2.04, 2.35) - smooth(t, 5.49, 5.81)
        else:
            down = np.array([*dst, Z]) + shift
            up = down + np.array([0, 0, LIFT - Z])
            path = [
                (0, park),
                (3.12, park),
                (4.12, above),
                (4.95, meet),
                (6.53, meet),
                (7.60, up),
                (8.48, down),
                (8.99, down),
                (9.71, up),
                (10.0, park),
            ]
            close = smooth(t, 5.04, 5.34) - smooth(t, 8.55, 8.86)
        targets.append((_move(t, path), OPEN + (CLOSED - OPEN) * close))
    return targets


def scripted(k, diagnostic=False):
    return np.array(
        [arm_targets(i, p, g) for i, (p, g) in enumerate(motion(k, diagnostic))]
    ).ravel()


def training_views(width=320):
    from .desk import specs

    cameras = specs(width=width, height=width * 3 // 4)
    for spec, offset, target, focal in zip(
        cameras,
        [(0.0, -1.01, 1.36), (0.064, 0.157, 0.033), (-0.061, -0.146, 0.057)],
        [(0.0, 0.0, 0.17), (0.066, 0.0, 0.123), (0.058, 0.005, 0.126)],
        (252, 156, 154),
    ):
        spec.update(
            offset=list(offset), look_at=list(target), fx_px=focal * width / 320
        )
        if spec["parent"] != "world":
            spec["up"] = [0, 0, -1]
    return cameras


def evaluate(trace):
    """Check unsupported flight, ordered grasps, overlap and a stable placement."""
    if (
        trace.ndim != 2
        or not len(trace)
        or trace.shape[1] != 70
        or not np.isfinite(trace).all()
        or not np.isin(trace[:, 50:], [0, 1]).all()
    ):
        raise ValueError("Invalid Panda trajectory or contact trace")
    positions = trace[:, 36:50].reshape(-1, 2, 7)[:, :, :3]
    events = trace[:, 50:].reshape(-1, 2, 2, 5).astype(bool)
    passes = []
    for i in range(len(trace) // PER_PASS):
        part, giver, src, dst = transfer(i)
        span = slice(i * PER_PASS, (i + 1) * PER_PASS)
        xyz = positions[span, part]
        contacts = events[span, :, part].reshape(-1, 5)
        held = contacts[:, :4].reshape(-1, 2, 2).all(axis=2)
        # Contact is measured at both 120 Hz physics ticks, height at the end of each control.
        airborne = ~contacts[:, 4] & np.repeat(xyz[:, 2] > 0.11, 2)
        overlap = np.flatnonzero(held.all(axis=1) & airborne)
        first = np.flatnonzero(held[:, giver] & ~held[:, 1 - giver] & airborne)
        last = np.flatnonzero(~held[:, giver] & held[:, 1 - giver] & airborne)
        ordered = bool(
            len(first)
            and len(overlap) >= 6
            and np.all(np.diff(overlap) == 1)
            and len(last)
            and np.all(np.diff(np.concatenate((first, overlap, last))) == 1)
            and contacts[0, 4]
            and np.count_nonzero(np.diff(contacts[:, 4])) == 2
            and np.linalg.norm(xyz[0, :2] - src) < 0.019
            and np.ptp(positions[span, 1 - part], axis=0).max() < 0.001
        )
        released = bool(contacts[-30:, 4].all() and not contacts[-30:, :4].any())
        offset = float(np.linalg.norm(xyz[-1, :2] - dst))
        stable = bool(
            np.ptp(xyz[-15:], axis=0).max() < 0.001 and abs(xyz[-1, 2] - Z) < 0.002
        )
        dropped = int((~contacts[:, 4] & ~held.any(axis=1)).sum())
        passes.append(
            dict(
                part=PARTS[part],
                giver=("left", "right")[giver],
                overlap_steps=len(overlap),
                overlap_controls=len(np.unique(overlap // 2)),
                ordered_handover=ordered,
                unsupported_steps=dropped,
                peak_height_m=float(xyz[:, 2].max()),
                offset_m=offset,
                released=released,
                stable=stable,
                success=bool(
                    ordered and not dropped and released and stable and offset < 0.019
                ),
            )
        )
    return dict(
        transfers=passes,
        success=bool(
            passes and len(trace) % PER_PASS == 0 and all(p["success"] for p in passes)
        ),
        contacts=events.sum(axis=(0, 1)).ravel().astype(int).tolist(),
        peak_height_m=float(positions[:, :, 2].max()),
        end_xyz=positions[-1].tolist(),
        released=bool(passes and passes[-1]["released"]),
    )
