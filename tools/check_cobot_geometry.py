"""A scene-specific, read-only right-wrist timing check for Cobot recordings.

The reference recording fixes the geometry and colour mask. A shift s
matches state i to image i+s. No images or labels are rewritten.
"""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import h5py
import numpy as np

from sim2hand.compat import compat_version, inspect_compat
from sim2hand.contracts import COBOT_RGB
from sim2hand.geometry import rotation
from sim2hand.inspect import decode, inspect_legacy, require
from sim2hand.storage import digest, write_json

CAMERA = "cam_right_wrist"
CORNERS = np.array(list(product((-0.025, 0.025), repeat=3)))
SHIFTS = np.arange(-2, 3)
META = (
    "stage_sha256",
    "robot_prim_path",
    "object_prim_path",
    "camera_paths",
    "object_pose_contract",
    "robot_root_pose_contract",
    "qpos_contract",
)
VARIANTS = ("primary", "single_pixel", "lower_contrast", "higher_contrast")


def project(objects, pose, intrinsic):
    """Return (x,y) of the highest vertex, using the USD camera convention."""
    require(np.isfinite(objects).all() and np.isfinite(pose).all(), "Invalid pose")
    require(
        intrinsic.shape == (3, 3)
        and np.isfinite(intrinsic).all()
        and intrinsic[0, 0] > 0
        and intrinsic[1, 1] > 0
        and np.allclose(intrinsic[2], (0, 0, 1))
        and intrinsic[0, 1] == intrinsic[1, 0] == 0,
        "Invalid intrinsics",
    )
    camera = rotation(pose[3:])
    out = []
    for obj in objects:
        local = (obj[:3] + CORNERS @ rotation(obj[3:]).T - pose[:3]) @ camera
        require((local[:, 2] < 0).all(), "Cube behind camera")
        pixels = (
            local[:, :2] / -local[:, 2:] * [intrinsic[0, 0], -intrinsic[1, 1]]
            + intrinsic[:2, 2]
        )
        out.append(pixels[pixels[:, 1].argmin()])
    return np.asarray(out)


def edges(rgb):
    """First matching pixel row. Missing detections remain missing."""
    r, g, b = rgb[80:205, :105].astype(np.int16).transpose(2, 0, 1)
    base = (r - g >= 6) & (g - b > 6) & (r > 70)

    def first(contrast, contiguous=True):
        mask = base & (r - b > contrast)
        if contiguous:
            mask = mask[:, :-2] & mask[:, 1:-1] & mask[:, 2:]
        rows = np.flatnonzero(mask.any(axis=1))
        return 80.5 + rows[0] if rows.size else np.nan

    return first(22), first(22, False), first(18), first(26)


def support(top):
    """Choose moving and stationary rows from geometry before reading pixels."""
    i = np.arange(2, len(top) - 2)
    x, y = top.T
    i = i[(x[i] >= 2) & (x[i] < 103) & (y[i] >= 82) & (y[i] < 203)]
    speed = np.maximum(abs(y[i] - y[i - 1]), abs(y[i] - y[i + 1]))
    return i[speed > 1], i[speed <= 0.1]


def stats(values):
    a = np.abs(values[np.isfinite(values)])
    if not len(a):
        return {"n": 0}
    return dict(
        n=len(a),
        mae=float(a.mean()),
        median=float(np.median(a)),
        p95=float(np.percentile(a, 95)),
    )


def shifted(values, delay):
    """Delay the observations without leaking a frame across a boundary."""
    out = np.full(len(values), np.nan)
    i = np.arange(len(values))
    valid = (i - delay >= 0) & (i - delay < len(values))
    out[valid] = values[i[valid] - delay]
    return out


def score(y, observed, selected):
    residual = observed[selected[:, None] + SHIFTS] - y[selected, None]
    shared = np.isfinite(residual).all(axis=1)
    common = residual[shared]
    scores = {str(k): stats(column) for k, column in zip(SHIFTS, common.T)}
    result = dict(
        selected=len(selected),
        common=len(common),
        missing=(~np.isfinite(residual)).sum(axis=0).tolist(),
        scores=scores,
        shift=None,
    )
    if len(common) < 10 or len(common) < 0.8 * len(selected):
        return dict(result, reason="insufficient_motion_or_coverage")
    first, second = np.argsort(np.abs(common).mean(axis=0))[:2]
    best = scores[str(SHIFTS[first])]
    gap = scores[str(SHIFTS[second])]["mae"] - best["mae"]
    result.update(best=int(SHIFTS[first]), gap=gap)
    if gap < 0.5 or best["median"] > 1.5:
        return dict(result, reason="ambiguous_or_poor_fit")
    return dict(result, shift=int(SHIFTS[first]), reason="resolved")


def evaluate(top, frames):
    moving, static = support(top)
    y = top[:, 1]
    readings, black = [], 0
    for blob in frames:
        image = decode(blob, (320, 240))
        black += int(not image.any())
        readings.append(edges(image))
    primary, *variants = np.asarray(readings).T
    result = score(y, primary, moving)
    result.update(
        rows=len(frames),
        black=black,
        detected=int(np.isfinite(primary).sum()),
        static_selected=len(static),
        stationary=stats(primary[static] - y[static]),
    )
    result["sensitivity"] = {
        name: score(y, v, moving)["shift"] for name, v in zip(VARIANTS[1:], variants)
    }
    controls = {}
    for delay in (-1, 1):
        check = score(y, shifted(primary, delay), moving)
        shift = result["shift"]
        expected = (
            None if shift is None or shift + delay not in SHIFTS else shift + delay
        )
        controls[str(delay)] = dict(
            shift=check["shift"],
            expected=expected,
            common=check["common"],
            reason=check["reason"],
        )
    result["controls"] = controls
    return result


def check_pose(observations, reference):
    joints = observations["qpos"][:, 7:13]
    root = observations["robot_root_pose"][:]
    require(np.max(abs(joints - reference["qpos"][0, 7:13])) <= 1e-4, "Right arm moved")
    require(
        np.max(abs(root - reference["robot_root_pose"][0])) <= 1e-5, "Robot root moved"
    )


def check_episode(path, native, pose, intrinsic, development=False):
    meta = inspect_legacy(path, "cobot", images=False)
    require(meta["format"] in COBOT_RGB, "Expected Cobot RGB")
    with h5py.File(path, "r") as f:
        for key in META:
            require(f.attrs[key] == native.attrs[key], f"Incompatible {key}")
        require(
            f.attrs["image_encoding"] == "jpeg"
            and f.attrs["image_color_space"] == "RGB"
            and f.attrs["image_width"] == 320
            and f.attrs["image_height"] == 240
            and f.attrs["nominal_fps"] == 5,
            "Expected 320x240 RGB JPEG at 5 Hz",
        )
        require(np.all(np.diff(f["sim_time"][:]) > 0), "Invalid clock")
        if development:
            for key in (
                "observations/object_pose",
                "observations/qpos",
                "observations/robot_root_pose",
                "physics_steps",
                "sim_time",
                "action",
            ):
                require(
                    np.array_equal(native[key][:], f[key][:]),
                    f"Reference differs in {key}",
                )
        obs = f["observations"]
        check_pose(obs, native["observations"])
        frames = obs["images/" + CAMERA]
        require(frames.shape == (len(f["action"]),), "Unexpected frame count")
        return evaluate(project(obs["object_pose"][:], pose, intrinsic), frames)


def audit(reference, archives, out, *, original):
    reference, archives, out = (Path(p).resolve() for p in (reference, archives, out))
    require(
        not out.is_relative_to(archives) and not out.is_relative_to(reference),
        "Keep output outside the source directories",
    )
    require(not out.exists(), "Choose a fresh output directory")
    files = sorted(archives.glob("episode_[0-9][0-9][0-9][0-9]_rgb.hdf5"))
    dev = Path(original).absolute()
    require(
        dev in files
        and all(
            p.is_file() and not p.is_symlink() and p.resolve().parent == archives
            for p in files
        ),
        "Invalid archive selection",
    )
    checked = inspect_compat(reference, "cobot")
    version = compat_version(reference)
    intrinsic = np.asarray(checked["checks"][CAMERA]["intrinsics"])
    with (
        h5py.File(version / "native.hdf5", "r") as native,
        h5py.File(version / "images.hdf5", "r") as rgb,
    ):
        stream = rgb["streams/" + CAMERA]
        poses = stream["pose"][:].astype(float)
        require(
            np.allclose(poses, poses[0], atol=1e-7, rtol=0), "Moving reference camera"
        )
        require(native.attrs["object_prim_path"] == "/Root/Cube", "Expected /Root/Cube")
        obs = native["observations"]
        check_pose(obs, obs)
        top = project(obs["object_pose"][:], poses[0], intrinsic)
        rebuilt = evaluate(top, stream["jpeg"])
        original = check_episode(dev, native, poses[0], intrinsic, development=True)
        held = {}
        for p in files:
            if p == dev:
                continue
            try:
                result = check_episode(p, native, poses[0], intrinsic)
            except (KeyError, OSError, ValueError) as exc:
                result = dict(reason="incompatible", error=str(exc), shift=None)
            held[p.stem[8:12]] = result
    summary = Counter(
        str(d["shift"]) if d["shift"] is not None else d["reason"]
        for d in held.values()
    )
    report = dict(
        camera=CAMERA,
        shift="state i versus JPEG i+s",
        render_id=checked["render_id"],
        tool_sha256=digest(Path(__file__)),
        files={p.name: digest(p) for p in files},
        rebuilt=rebuilt,
        original=original,
        held_out=held,
        counts=dict(summary),
    )
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "timing.json", report)
    print("Development shifts (rebuilt, original)", rebuilt["shift"], original["shift"])
    print("Other episodes", dict(summary))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Rebuilt reference episode")
    parser.add_argument(
        "archives", type=Path, help="Directory of archived RGB episodes"
    )
    parser.add_argument(
        "--original",
        required=True,
        type=Path,
        help="Original RGB file inside archives matching the rebuilt episode",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit(args.reference, args.archives, args.out, original=args.original)
