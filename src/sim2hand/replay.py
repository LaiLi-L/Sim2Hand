"""State reconstruction and open-loop controller replay are separate experiments."""

from pathlib import Path
import csv
import time

import h5py
import numpy as np

from .episode import inspect_episode, metadata
from .geometry import state_error, angle_deg
from .inspect import require
from .storage import write_json


def replay(source, out, *, mode, **runtime):
    src = Path(source).resolve()
    dest = Path(out).resolve()
    if mode == "state":
        from .render import render

        return render(src, dest, online=False, **runtime)
    if mode != "action":
        raise ValueError("Choose state or action")
    from .adapters.isaac.desk import VERSION
    from .adapters.isaac.handover import PROFILE as PANDA
    from .render import exclusive
    from .runtime import launch

    require(
        src.is_dir() and (src / "manifest.json").exists(),
        "Action replay needs a full-rate episode, not sparse native HDF5",
    )
    require(src != dest and not src.is_relative_to(dest), "Select a separate output")
    check = inspect_episode(src)
    m = metadata(src, verify=False)
    scene = m["scene"]
    require(
        scene["profile"] in (VERSION, PANDA)
        and scene["backend"] == "isaac"
        and not scene["diagnostic"],
        "No matching full-rate controller and scene restorer",
    )
    require(
        len(m["segments"]) == 1 and not check["missing_ticks"] and not check["missed"],
        "Action replay requires one complete segment with no missing ticks",
    )
    with exclusive(dest):
        job = dict(
            mode="action", source=str(src), seed=scene["seed"], variant=scene["variant"]
        )
        run = launch(job, dest / "logs", **runtime)
        write_json(
            dest / "action-replay.json",
            dict(source_sha256=m["trajectory_sha256"], **run),
        )
        return run


def _pose_error(a, b):
    return float(np.linalg.norm(a[:3] - b[:3])), angle_deg(a[3:], b[3:])


def _object_drift(a, b):
    """Worst translation and rotation across all registered dynamic bodies."""
    require(a.shape == b.shape and len(a) > 0, "Changed replay object registry")
    errors = np.array([_pose_error(x, y) for x, y in zip(a, b, strict=True)])
    require(np.isfinite(errors).all(), "Non-finite object replay error")
    return errors.max(axis=0).tolist()


def _crossings(values):
    return [
        np.flatnonzero(np.diff(np.r_[False, col].astype(int))).tolist()
        for col in values.T
    ]


def run_actions(host, source, root, event):
    """In the worker. The sole restore is immediately before the command loop."""
    with (
        h5py.File(Path(source) / "trajectory.hdf5", "r") as f,
        (root / "drift.csv").open("w", newline="", encoding="utf-8") as out,
    ):
        scene = host.describe()
        angular = np.asarray(scene["units"]) == "rad"
        compare = getattr(host, "compare", state_error)
        limits = [0.005 if angular.any() else 0.001, 0.001, 0.001, 0.5]
        initial = f["initial"]
        keys = ["q", "root", "objects", "mounts"]
        state = {k: initial[k][0] for k in keys}
        before = host.snapshot()
        init_delta = compare(state, before)
        has_vel = "velocity" in initial
        if has_vel:
            state["velocity"] = initial["velocity"][0]
        host.restore(state)
        if has_vel:
            host.set_velocity(state["velocity"])
        else:
            require(
                np.all(init_delta <= [1e-5, 1e-5, 1e-5, 0.01]),
                "Historical episode lacks velocity and deterministic bootstrap differs",
            )
        initial_delta = compare(state, host.snapshot())
        require(
            np.all(initial_delta <= limits),
            "Initial state mismatch",
        )
        start = host.stamp()
        c = f["commands"]
        s = f["samples"]
        n = len(c["action"])
        require(
            c["events"].shape == (n, len(scene["event_names"])), "Missing contact log"
        )
        writer = csv.writer(out)
        writer.writerow(
            [
                "control_id",
                "physics_delta",
                "joint_max_m",
                "joint_max_rad",
                "sample_id",
                "object_m",
                "object_deg",
                "event_match",
            ]
        )
        j = 0
        indices = s["source"][:]
        poses = s["objects"]
        contacts = np.empty(c["events"].shape, np.int32)
        ref = c["events"][:]
        joint = radians = position = rotation = 0.0
        begin = time.perf_counter()
        event("replay", controls=n)
        for lo in range(0, n, 1024):
            sl = slice(lo, lo + 1024)
            targets = c["action"][sl]
            q = c["post_q"][sl]
            ids = c["control_id"][sl]
            for k, u in enumerate(targets):
                i = k + lo
                host.apply(u)
                host.step()
                got = host.snapshot()
                contacts[i] = got["events"]
                delta = np.abs(got["q"] - q[k])
                require(np.isfinite(delta).all(), "Non-finite replay state")
                err = float(delta[~angular].max(initial=0))
                rad = float(delta[angular].max(initial=0))
                radians = max(radians, rad)
                joint = max(joint, err)
                sample_id = dist = deg = ""
                if j < len(indices) and i == indices[j]:
                    dist, deg = _object_drift(got["objects"], poses[j])
                    position = max(position, dist)
                    rotation = max(rotation, deg)
                    sample_id = j
                    j += 1
                count = host.stamp().physics_step - start.physics_step
                writer.writerow(
                    [
                        int(ids[k]),
                        count,
                        err,
                        rad,
                        sample_id,
                        dist,
                        deg,
                        int(np.array_equal(ref[i], contacts[i])),
                    ]
                )
                require(count == 2 * (i + 1), "Wrong replay substep count")
        end = host.stamp()
        require(j == len(indices), "Missing samples in replay")
        mismatch = np.flatnonzero(np.any(contacts != ref, axis=1))
        final_m, final_deg = _object_drift(got["objects"], f["final/objects"][0])
        elapsed = time.perf_counter() - begin
        expected = float(f["final/time"][0] - initial["time"][0])
        time_error = abs((end.sim_time - start.sim_time) - expected)
        passed = bool(
            joint <= 0.001
            and radians <= 0.005
            and max(position, final_m) <= 0.001
            and max(rotation, final_deg) <= 0.5
            and not len(mismatch)
            and time_error < 1e-8
        )
        return dict(
            passed=passed,
            mode="action",
            controls=n,
            samples=j,
            physical_steps=count,
            restores=1,
            wall_s=elapsed,
            initial_error=initial_delta.tolist(),
            velocities="recorded" if has_vel else "deterministic reset, not recorded",
            sim_time_error_s=time_error,
            max_joint_m=joint,
            max_joint_rad=radians,
            objects=scene["objects"],
            event_names=scene["event_names"],
            max_sample_object_m=position,
            max_sample_object_deg=rotation,
            final_object_m=final_m,
            final_object_deg=final_deg,
            contact_mismatches=mismatch.tolist(),
            reference_edges=_crossings(ref),
            replay_edges=_crossings(contacts),
            limitation="Open loop with the same drive settings. Solver caches are not serialized. Body pose checked at scheduled samples and terminal only.",
        )
