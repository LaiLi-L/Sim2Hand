"""Streaming integrity and cross-stream checks for s2h.episode.v1."""

import json
from pathlib import Path

import h5py
import numpy as np

from .clock import Clock
from .inspect import RowError, check_rows, dataset, require
from .storage import digest


def metadata(path, verify=True):
    path = Path(path)
    meta = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    require(meta.get("schema") == "s2h.episode.v1", "Unsupported episode schema")
    require(
        meta["status"] == "complete",
        "Incomplete recording: " + meta.get("reason", "writer did not finish"),
    )
    if verify:
        require(
            digest(path / "trajectory.hdf5") == meta["trajectory_sha256"],
            "Trajectory digest mismatch",
        )
    return meta


def _check_columns(f, name, n, fields):
    for key, tail in fields.items():
        dataset(f, f"{name}/{key}", (n, *tail))
    for key in f[name]:
        ds = f[name][key]
        require(
            ds.shape[0] == n and ds.dtype.kind in "ifub", f"Bad column {name}/{key}"
        )
        for i in range(0, n, 2048):
            values = ds[i : i + 2048]
            check_rows(np.isfinite(values), "Non-finite value", key, i, name)
            if key in ("root", "other_roots", "objects", "mounts"):
                require(values.shape[-1] == 7, f"Invalid pose {name}/{key}")
                check_rows(
                    np.isclose(
                        np.linalg.norm(values[..., 3:], axis=-1), 1, atol=0.0001
                    ),
                    "Invalid pose quaternion",
                    key,
                    i,
                    name,
                )


def _read(group, start, end, fields):
    return {key: group[key][start:end] for key in fields}


def inspect_episode(path, profile=None, images=True):
    path = Path(path)
    if (path / "render.json").is_file():
        from .render import inspect_render

        return inspect_render(path, profile, images)
    m = metadata(path)
    scene = m["scene"]
    require(
        profile is None or profile == scene["profile"], "Profile conflicts with scene"
    )
    n, count = m["samples"], m["controls"]
    require(
        0 < n <= count and len(m["segments"]) > 0,
        "Empty episode or inconsistent counts",
    )
    width = len(scene["joints"])
    require(
        len(scene["units"]) == width
        and all(isinstance(u, str) and u.strip() for u in scene["units"]),
        "Missing or inconsistent joint units",
    )
    if scene["profile"] in ("cartesian_desk_1", "synthetic_cartesian"):
        require(
            scene["units"] == ["m"] * width,
            "Cartesian desk positions must be in metres",
        )
    handover = scene["profile"] == "panda_handover_1"
    if handover:
        from .adapters.isaac.handover import UNITS, JOINTS, PARTS, EVENT_NAMES, MOUNTS

        require(
            scene["units"] == UNITS
            and scene["joints"]
            == scene["action_names"]
            == [r + "/" + j for r in ("PandaL", "PandaR") for j in JOINTS]
            and scene["objects"]
            == PARTS + (["Calibration"] if scene["diagnostic"] else [])
            and scene["variant"] == "panda"
            and scene["asset"]["kind"] == "franka_description"
            and scene["asset"]["version"] == scene["profile"]
            and scene["mounts"] == MOUNTS
            and scene["event_names"] == EVENT_NAMES
            and scene["clock"]["hz"] == 60
            and scene["physics_dt"] == 1 / 120,
            "Invalid dual Panda joint or body registry",
        )
    if scene["profile"] == "dual_panda_joint16_osc14_left_first_v2":
        require(
            scene["units"] == (["rad"] * 7 + ["m"]) * 2,
            "Panda angle and opening units must be rad and m",
        )
    shared = dict.fromkeys(("segment", "tick", "time", "physics_step"), ())
    links = dict.fromkeys(("control_id", "source", "loop", "end_ns"), ())
    states = dict(q=(width,))
    if scene["profile"] == "mujoco_qpos_v1":
        units = scene["units"]
        quaternion_entries = units.count("unitless")
        require(
            scene["backend"] == "mujoco"
            and set(units) <= {"rad", "m", "unitless"}
            and quaternion_entries % 4 == 0
            and quaternion_entries >= 4 * len(scene["objects"]),
            "Invalid MuJoCo joint or quaternion units",
        )
        states["velocity"] = (width - quaternion_entries // 4,)
    if scene["profile"] == "isaac_portable_v1":
        from .adapters.isaac.bundle import validate_registry

        validate_registry(scene)
        states["root"] = (7,)
        if len(scene["actors"]) > 1:
            states["other_roots"] = (len(scene["actors"]) - 1, 7)
    for key in ("objects", "mounts"):
        if scene.get(key):
            states[key] = (len(scene[key]), 7)
    if handover:
        states.update(root=(7,), events=(len(EVENT_NAMES),), velocity=(30,))
    command = dict(
        **shared,
        **links,
        pre_q=(width,),
        post_q=(width,),
        action=(len(scene["action_names"]),),
        begin=(),
        begin_tick=(),
        begin_physics=(),
        submit_ns=(),
        input_seq=(),
    )
    if handover:
        command["events"] = (len(EVENT_NAMES),)
    sample = dict(**shared, **states, **links, sample_id=(), missed=(), target_time=())
    rate = m["plan"]["requested"]["record_hz"]
    clock = Clock(
        scene["clock"]["hz"],
        rate,
        variable=scene["clock"].get("variable", False),
        legacy_deadlines="variable_deadline_ulps" not in m,
    )
    if "variable_deadline_ulps" in m:
        ulps = m["variable_deadline_ulps"]
        require(
            clock.variable and type(ulps) is int and ulps == clock.deadline_ulps,
            "Unsupported variable_deadline_ulps",
        )
    selected = set(np.linspace(0, n - 1, min(n, 241), dtype=int)) | {n // 2}
    rows, notes = [], []
    anomalies = []
    anomaly_count = 0
    missed = gaps = k = j = 0
    dt_min, dt_max = float("inf"), 0.0
    with h5py.File(path / "trajectory.hdf5", "r") as f:
        _check_columns(f, "commands", count, command)
        _check_columns(f, "samples", n, sample)
        for key in ("initial", "final"):
            _check_columns(f, key, len(m["segments"]), dict(**states, **shared))
        block_start = -1
        for seg, spec in enumerate(m["segments"]):
            require(
                spec["id"] == seg
                and f["initial/segment"][seg] == seg == f["final/segment"][seg],
                "Bad segment ID",
            )
            clock.reset(int(f["initial/tick"][seg]), float(f["initial/time"][seg]))
            last_phys = f["initial/physics_step"][seg]
            last_id = -1
            prior = None
            segment_start = j
            pending_gaps = 0
            stop = k + spec["controls"]
            require(k <= stop <= count, "Control count mismatch")
            for lo in range(k, stop, 1024):
                cmd = _read(f["commands"], lo, min(stop, lo + 1024), command)
                if handover:
                    require(
                        np.isin(cmd["events"], [0, 1]).all()
                        and np.all(cmd["physics_step"] - cmd["begin_physics"] == 2),
                        "Panda requires binary contact flags and two physics steps per command",
                    )
                for z in range(len(cmd["time"])):
                    if not (
                        cmd["source"][z] == k
                        and cmd["segment"][z] == seg
                        and cmd["control_id"][z] > last_id
                    ):
                        raise RowError(
                            f"Command identity/order mismatch at {k}",
                            "commands",
                            k,
                            "control_id",
                        )
                    if not (
                        cmd["begin_tick"][z] == clock.tick
                        and cmd["begin"][z] == clock.time
                        and cmd["begin_physics"][z] == last_phys
                        and cmd["end_ns"][z] >= cmd["submit_ns"][z]
                    ):
                        raise RowError(
                            f"Command interval mismatch at {k}", "commands", k, "begin"
                        )
                    phys = cmd["physics_step"][z]
                    if not (
                        (phys == last_phys == -1)
                        or (last_phys >= 0 and phys > last_phys)
                    ):
                        raise RowError(
                            f"Physics tick mismatch at {k}",
                            "commands",
                            k,
                            "physics_step",
                        )
                    last_phys, last_id = phys, cmd["control_id"][z]
                    tick = int(cmd["tick"][z])
                    pending_gaps += tick - clock.tick - 1
                    try:
                        target = clock.advance(tick, float(cmd["time"][z]))
                    except ValueError as exc:
                        field = "tick" if tick <= clock.tick else "time"
                        raise RowError(str(exc), "commands", k, field) from exc
                    if target:
                        require(j < n, "Missing scheduled sample")
                        if not block_start <= j < block_start + 1024 or block_start < 0:
                            block_start = j
                            samples = _read(f["samples"], j, min(j + 1024, n), sample)
                        ix = j - block_start
                        if not (
                            samples["sample_id"][ix] == j
                            and all(
                                samples[key][ix] == cmd[key][z]
                                for key in (*shared, *links)
                            )
                        ):
                            raise RowError(
                                f"Source ID or phase mismatch at sample {j}",
                                "samples",
                                j,
                                "source",
                            )
                        if not np.array_equal(samples["q"][ix], cmd["post_q"][z]):
                            raise RowError(
                                f"State phase mismatch at sample {j}", "samples", j, "q"
                            )
                        if not (
                            abs(samples["target_time"][ix] - target.target) < 1e-9
                            and samples["missed"][ix] == target.missed
                        ):
                            raise RowError(
                                f"Sampling schedule mismatch at {j}",
                                "samples",
                                j,
                                "target_time",
                            )
                        if handover:
                            require(
                                np.array_equal(samples["events"][ix], cmd["events"][z]),
                                f"Contact phase mismatch at sample {j}",
                            )
                        if prior is not None:
                            gap = target.actual - prior
                            dt_min, dt_max = min(dt_min, gap), max(dt_max, gap)
                        if target.missed or pending_gaps:
                            anomaly_count += 1
                            if len(anomalies) < 8:
                                anomalies.append(
                                    dict(
                                        id=j,
                                        code="clock",
                                        segment=seg,
                                        missing_ticks=pending_gaps,
                                        missed=target.missed,
                                        dt_s=None if prior is None else gap,
                                    )
                                )
                                selected.update((j, j + 1))
                                if j > segment_start and (
                                    not rows or rows[-1]["id"] != j - 1
                                ):
                                    rows.append(_context_row(f, j - 1))
                            pending_gaps = 0
                        prior = target.actual
                        if j in selected:
                            row = dict(
                                id=j,
                                segment=seg,
                                source=k,
                                control=int(last_id),
                                t=target.actual,
                                target=target.target,
                                q=cmd["post_q"][z].tolist(),
                                pre=cmd["pre_q"][z].tolist(),
                                action=cmd["action"][z].tolist(),
                            )
                            if "objects" in samples:
                                row["objects"] = samples["objects"][ix].tolist()
                            rows.append(row)
                        j += 1
                    k += 1
            if pending_gaps:
                anomaly_count += 1
                if len(anomalies) < 8:
                    last = j - 1 if j > segment_start else None
                    anomalies.append(
                        dict(
                            id=last,
                            code="tail",
                            segment=seg,
                            missing_ticks=pending_gaps,
                            missed=0,
                            dt_s=None,
                        )
                    )
                    if last is not None and (not rows or rows[-1]["id"] != last):
                        rows.append(_context_row(f, last))
            require(
                clock.count == spec["samples"]
                and clock.missed == spec["missed"]
                and clock.missing_ticks == spec["missing_ticks"],
                f"Segment {seg} clock totals differ",
            )
            require(
                clock.tick == f["final/tick"][seg]
                and clock.time == f["final/time"][seg]
                and last_phys == f["final/physics_step"][seg],
                f"Segment {seg} boundary differs",
            )
            if spec["controls"]:
                require(
                    np.array_equal(f["final/q"][seg], f["commands/post_q"][stop - 1]),
                    "Final state differs",
                )
            missed += clock.missed
            gaps += clock.missing_ticks
    require(k == count and j == n, "Unreferenced rows")
    if gaps or missed:
        notes.append(
            f"Source gaps {gaps}, missed deadlines {missed}. No frames backfilled."
        )
    backend = scene["backend"]
    from .pressure import writer_summary

    writer = writer_summary(m)
    if writer["status"] == "waited":
        notes.append(
            f"State writer blocked {writer['waits']} times for {writer['blocked_s']:.4f} s. Check disk speed and queue limits."
        )
    return dict(
        format=m["schema"],
        episode_id=m["episode_id"],
        profile=scene["profile"],
        backend=backend,
        synthetic=scene.get("synthetic", False),
        task=scene.get("task", ""),
        frames=n,
        controls=count,
        nominal_fps=rate,
        phase=m["phase"],
        action_key="/commands/action",
        action_dim=len(scene["action_names"]),
        action_semantics=scene.get("controller", "host"),
        state_dim=width,
        joints=scene["joints"],
        action_names=scene["action_names"],
        units=scene["units"],
        cameras=[c["id"] for c in scene.get("cameras", [])],
        decoded=0,
        dt_range=[dt_min, dt_max] if dt_max else None,
        missed=missed,
        missing_ticks=gaps,
        notes=notes,
        samples=rows,
        anomalies=anomalies,
        anomaly_count=anomaly_count,
        writer=m["writer"],
        queue=writer,
        capabilities=dict(
            inspectable="yes",
            renderable=(
                "no: adapter is capture only"
                if scene.get("capabilities", {}).get("restore") is False
                else "requires scene preflight"
            )
            if scene.get("cameras")
            else "no cameras",
            action_replayable="requires controller and initial conditions",
            trainable="unverified: target loader",
        ),
    )


def _context_row(f, j):
    """One already-checked row preceding a gap, even at an HDF5 block boundary."""
    s = f["samples"]
    source = int(s["source"][j])
    row = dict(
        id=j,
        segment=int(s["segment"][j]),
        source=source,
        control=int(s["control_id"][j]),
        t=float(s["time"][j]),
        target=float(s["target_time"][j]),
        q=s["q"][j].tolist(),
        pre=f["commands/pre_q"][source].tolist(),
        action=f["commands/action"][source].tolist(),
    )
    if "objects" in s:
        row["objects"] = s["objects"][j].tolist()
    return row
