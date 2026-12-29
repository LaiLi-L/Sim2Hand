"""Two real CPU physics runs, with and without the recorder. No rendering.

Each row contains control ID, physics tick, time in seconds, the 14 native OSC
inputs in robot0/robot1 order, 16 post-step joints in left-first order, then
six free-body xyz/wxyz poses. The third matrix comes from the saved episode.
"""

import argparse
from io import BytesIO
import json
from pathlib import Path
import platform
from zipfile import ZipFile, ZIP_DEFLATED

import h5py
import numpy as np

from sim2hand.adapters.robosuite import demo
from sim2hand.contracts import PANDA_MODEL
from sim2hand.episode import metadata
from sim2hand.inspect import inspect, require
from sim2hand.storage import write_json
from sim2hand.suites import PANDA_VERSIONS

PLATFORMS = ("Windows", "Linux")


def compare(traces):
    require(
        traces.ndim == 3
        and traces.shape[0] == 3
        and traces.shape[2] == 75
        and traces.shape[1] >= 2
        and np.isfinite(traces).all(),
        "Expected bare, attached and recorded dual Panda traces",
    )
    bare, attached, saved = traces
    n = len(saved)
    steps = np.arange(n)
    require(
        np.array_equal(attached, saved)
        and np.array_equal(bare[:, :17], saved[:, :17])
        and np.array_equal(saved[:, 0], steps)
        and np.array_equal(saved[:, 1], 25 * (steps + 1))
        and np.allclose(saved[:, 2], (steps + 1) / 20, rtol=0, atol=1e-8)
        and np.max(abs(saved[:, 3:17])) <= 1,
        "Missing or changed command, clock or observation",
    )
    errors = abs(saved - bare)
    ranges = np.ptp(saved[:, 17:33], axis=0).reshape(2, 8)
    # A moving gripper alone is insufficient for verifying both articulations.
    rotations = saved[:, 33:].reshape(n, 6, 7)[:, :, 3:]
    require(
        errors.max() <= 1e-6 and np.all(ranges[:, :7].max(axis=1) > 1e-4),
        "Recorder altered physics or the arms did not move",
    )
    require(
        np.allclose(np.linalg.norm(rotations, axis=2), 1, rtol=0, atol=1e-6),
        "Expected unit free-body quaternions",
    )
    dt = np.diff(saved[:, 2])
    return dict(
        controls=n,
        samples=n,
        missing=0,
        physical_steps=int(saved[-1, 1]),
        native_commands_exact=True,
        recorded_states_exact=True,
        max_q_error=float(errors[:, 17:33].max()),
        max_object_component_error=float(errors[:, 33:].max()),
        motion=float(ranges.max()),
        dt_range=[float(dt.min()), float(dt.max())],
        profile=PANDA_MODEL,
    )


def measure(out, steps):
    attached = demo(out, steps=steps, trace_native=True)
    bare = demo(None, steps=steps, attach_session=False, trace_native=True)
    report = inspect(out)
    scene = metadata(out)["scene"]
    require(
        report["controls"] == report["frames"] == steps
        and not report["missing_ticks"]
        and not report["missed"]
        and scene["profile"] == PANDA_MODEL
        and len(scene["objects"]) == 6,
        "Unexpected recorder stream",
    )
    with h5py.File(out / "trajectory.hdf5", "r") as f:
        c, s = f["commands"], f["samples"]
        # Independently undo the left-first order before checking env.step inputs.
        actions = c["action"][:]
        saved = np.column_stack(
            [
                s["control_id"][:],
                s["physics_step"][:],
                s["time"][:],
                actions[:, 7:],
                actions[:, :7],
                s["q"][:],
                s["objects"][:].reshape(steps, -1),
            ]
        )
    traces = np.stack([bare, attached, saved])
    result = compare(traces)
    result.update(
        system=platform.system(),
        python=platform.python_version(),
        robosuite=scene["version"],
        mujoco=scene["mujoco"],
        numpy=np.__version__,
        objects=scene["objects"],
        joints=scene["joints"],
        seed=scene["seed"],
    )
    np.save(out / "comparison.npy", traces, allow_pickle=False)
    write_json(out / "comparison.json", result)
    print(
        out / "comparison.json",
        {
            k: result[k]
            for k in (
                "controls",
                "physical_steps",
                "max_q_error",
                "max_object_component_error",
            )
        },
    )


def verify(path):
    with ZipFile(path) as z:
        require(
            sorted(z.namelist())
            == sorted(["mujoco.json", *(k + ".npy" for k in PLATFORMS)])
            and sum(x.file_size for x in z.infolist()) < 2 * 1024**2,
            "Unexpected MuJoCo archive",
        )
        summary = json.loads(z.read("mujoco.json"))
        require(
            summary == json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            and set(summary) == set(PLATFORMS),
            "MuJoCo summaries differ",
        )
        recorded = []
        for system in PLATFORMS:
            item = summary[system]
            traces = np.load(BytesIO(z.read(system + ".npy")), allow_pickle=False)
            result = compare(traces)
            recorded.append(traces[2])
            require(
                item["system"] == system
                and item["mujoco"] == summary["Windows"]["mujoco"]
                and item["mujoco"] in PANDA_VERSIONS
                and item["robosuite"] == PANDA_VERSIONS[item["mujoco"]]
                and item["seed"] == 1
                and len(set(item["objects"])) == 6
                and len(set(item["joints"])) == 16
                and item["objects"] == summary["Windows"]["objects"]
                and item["joints"] == summary["Windows"]["joints"]
                and result["controls"] == 120
                and all(item[k] == v for k, v in result.items()),
                "Cannot reproduce " + system + " host check",
            )
            print(
                system,
                "MuJoCo",
                result["physical_steps"],
                "physics steps, max joint difference",
                result["max_q_error"],
            )
        # Within-host agreement and cross-host reproducibility are different checks.
        win, linux = recorded
        require(
            np.array_equal(win[:, :17], linux[:, :17]),
            "Windows and Linux commands or timestamps differ",
        )
        x, y = (t[:, 33:].reshape(len(t), 6, 7) for t in recorded)
        distance = np.linalg.norm(x[:, :, :3] - y[:, :, :3], axis=2)
        q, r = x[:, :, 3:], y[:, :, 3:]
        dot = np.sum(q * r, axis=2) / (
            np.linalg.norm(q, axis=2) * np.linalg.norm(r, axis=2)
        )
        angle = 2 * np.degrees(np.arccos(np.clip(abs(dot), 0, 1)))
        print(
            "Windows vs Linux, identical commands and clocks. Max object difference",
            f"{1000 * distance.max():.6f} mm, {angle.max():.6f} degrees",
        )


def pack(out, folders):
    out.mkdir(parents=True, exist_ok=True)
    archive = out / "mujoco.zip"
    summary = {}
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
        for key, folder in zip(PLATFORMS, folders, strict=True):
            summary[key] = json.loads(
                (folder / "comparison.json").read_text(encoding="utf-8")
            )
            z.write(folder / "comparison.npy", key + ".npy")
        write_json(out / "mujoco.json", summary)
        z.write(out / "mujoco.json", "mujoco.json")
    verify(archive)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    dst = ap.add_mutually_exclusive_group(required=True)
    dst.add_argument("--out", type=Path)
    dst.add_argument(
        "--verify",
        type=Path,
        help="Verify the measured pair archive without a simulator",
    )
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--pack", type=Path, nargs=2, metavar=("WINDOWS", "LINUX"))
    args = ap.parse_args()
    if args.pack and not args.out:
        ap.error("--pack requires --out")
    if args.verify:
        verify(args.verify)
    elif args.pack:
        pack(args.out, args.pack)
    else:
        measure(args.out, args.steps)
