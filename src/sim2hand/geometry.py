"""Metric poses use xyz + scalar-first unit quaternions, USD cameras face -Z."""

import numpy as np


def rotation(q):
    q = np.asarray(q, dtype=float)
    if (
        q.shape != (4,)
        or not np.isfinite(q).all()
        or abs(np.linalg.norm(q) - 1) > 0.001
    ):
        raise ValueError("Expected unit wxyz quaternion")
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * x * x - 2 * z * z, 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * x * x - 2 * y * y],
        ]
    )


def quaternion(r):
    r = np.asarray(r, dtype=float)
    if (
        r.shape != (3, 3)
        or not np.allclose(r.T @ r, np.eye(3), atol=1e-6)
        or np.linalg.det(r) < 0
    ):
        raise ValueError("Invalid camera rotation")
    # Select the dominant diagonal entry, including rotations close to pi.
    trace = np.trace(r)
    if trace > 0:
        q = np.array(
            [1 + trace, r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]
        )
    else:
        i = int(np.argmax(np.diag(r)))
        j, k = (i + 1) % 3, (i + 2) % 3
        q = np.empty(4)
        q[0] = r[k, j] - r[j, k]
        q[i + 1] = 1 + 2 * r[i, i] - trace
        q[j + 1] = r[j, i] + r[i, j]
        q[k + 1] = r[k, i] + r[i, k]
    return q / np.linalg.norm(q)


def angle_deg(a, b):
    return float(
        np.degrees(
            2
            * np.arccos(
                np.clip(
                    abs(np.dot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b)), 0, 1
                )
            )
        )
    )


def camera_pose(spec, mounts):
    parent = mounts.get(spec["parent"])
    if parent is None:
        if spec["parent"] != "world":
            raise ValueError("Unknown camera mount: " + spec["parent"])
        parent = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    p = np.asarray(spec["offset"], dtype=float)
    back = p - np.asarray(spec["look_at"], dtype=float)
    if np.linalg.norm(back) < 1e-7:
        raise ValueError("Camera and aim point coincide")
    back /= np.linalg.norm(back)
    up = (
        np.array([0.0, 0.0, 1.0])
        if abs(back[2]) < 0.9999
        else np.array([0.0, 1.0, 0.0])
    )
    if "up" in spec:
        up = np.asarray(spec["up"], dtype=float)
        if up.shape != (3,) or not np.isfinite(up).all():
            raise ValueError("Camera up must be a finite vector")
    right = np.cross(up, back)
    if np.linalg.norm(right) < 1e-7:
        raise ValueError("Camera up and optical axis are parallel")
    right /= np.linalg.norm(right)
    r = rotation(parent[3:])
    axes = r @ np.column_stack((right, np.cross(back, right), back))
    return np.r_[parent[:3] + r @ p, quaternion(axes)]


def project(point, pose, spec):
    """Continuous coordinates with origin at the outer corner of the top-left pixel."""
    x, y, z = rotation(pose[3:]).T @ (np.asarray(point) - pose[:3])
    if z >= -1e-6:
        return np.array([np.nan, np.nan])
    return np.array(spec["resolution"]) * 0.5 + np.array([x, -y]) * spec["fx_px"] / (-z)


def state_error(state, actual):
    dq = np.abs(actual["q"] - state["q"]).reshape(2, 5)
    pairs = [(state["root"], actual["root"])]
    for name in ("objects", "mounts"):
        if state[name].shape != actual[name].shape:
            raise ValueError(f"Changed {name} registry")
        pairs.extend(zip(state[name], actual[name]))
    return np.array(
        [
            dq[:, :3].max(),
            dq[:, 3:].max(),
            max(np.linalg.norm(x[:3] - y[:3]) for x, y in pairs),
            max(angle_deg(x[3:], y[3:]) for x, y in pairs),
        ]
    )


def marker(rgb):
    """Centroid of the magenta probe in diagnostic renders only."""
    r, g, b = np.moveaxis(rgb.astype(float), -1, 0)
    signal = np.minimum(r, b) - g
    mask = (signal > 75) & (r > 125) & (b > 115)
    if mask.sum() < 7:
        return None
    y, x = np.nonzero(mask)
    w = signal[mask]
    return np.array([np.average(x + 0.5, weights=w), np.average(y + 0.5, weights=w)])


def alignment(observed, predicted, resolution=(320, 240)):
    """Score native pixels at a fixed visual angle on the 4:3 desk cameras."""
    width, height = resolution
    if width not in (320, 640, 960, 1280) or width * 3 != height * 4:
        raise ValueError("No diagnostic profile for this image size")
    scale = width / 320
    x = np.asarray(predicted, dtype=float)
    y = np.asarray(observed, dtype=float)
    eligible = (
        np.isfinite(x).all(axis=1)
        & np.isfinite(y).all(axis=1)
        & (x > 9 * scale).all(axis=1)
        & (x < np.array(resolution) - 9 * scale).all(axis=1)
    )
    step = np.linalg.norm(np.diff(x, axis=0), axis=1) > 6.0 * scale
    eligible &= np.r_[False, step] & np.r_[step, False]
    ids = np.where(eligible)[0]
    if len(ids) < 10:
        raise ValueError(
            f"Insufficient visible motion evidence: {len(ids)}/10 usable samples"
        )
    errors = {s: np.linalg.norm(x[ids + s] - y[ids], axis=1) for s in (-1, 0, 1)}
    scores = {s: float(np.median(v)) for s, v in errors.items()}
    best = min(scores, key=scores.get)
    p95 = float(np.percentile(errors[0], 95))
    if best != 0 or p95 > 2 * scale or min(scores[-1], scores[1]) <= scores[0]:
        raise ValueError(
            f"Visual phase mismatch: lag={best}, p95={p95:.3f}px, medians={scores}"
        )
    result = dict(
        eligible=len(ids), p95_px=p95, best_lag=best, median_px=scores, ids=ids.tolist()
    )
    if scale != 1:
        result.update(
            reference_p95_px=p95 / scale,
            limit_px=2 * scale,
            resolution=list(resolution),
            reference_resolution=[320, 240],
        )
    return result
