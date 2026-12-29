"""Offline LeRobot 2.1 conversion. Optional loader imports are confined to export."""

from __future__ import annotations
from contextlib import contextmanager
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from .contracts import CAMERAS, COBOT_RGB, PANDA_MODEL, swap_osc
from .inspect import inspect, require, legacy_blocks, decode, RowError
from .storage import digest, write_json

LOADER_VERSION = "0.3.3"
LOADER_TIME_TOLERANCE_S = 1e-4
HORIZON = 16
ARM = np.array([True] * 6 + [False] + [True] * 6 + [False])


def model_arrays(kind, state, actions):
    """Internal OpenPI-style adapter only. Deltas are relative to the one current observation."""
    state = np.asarray(state, dtype=np.float32)
    actions = np.array(actions, dtype=np.float32, copy=True)
    if kind not in ("cobot", "panda") or state.shape != (
        (14,) if kind == "cobot" else (16,)
    ):
        raise ValueError("Wrong model profile or state")
    if (
        actions.ndim != 2
        or actions.shape[-1] != 14
        or len(actions) == 0
        or not np.isfinite(actions).all()
        or not np.isfinite(state).all()
    ):
        raise ValueError("Expected a finite (horizon,14) action window")
    if kind == "cobot":
        actions[:, ARM] -= state[ARM]
    return np.pad(state, (0, 32 - len(state))), np.pad(actions, ((0, 0), (0, 18)))


def native_actions(kind, state, model_actions):
    """Invert padding and the profile-specific change into robot commands."""
    state = np.asarray(state)
    actions = np.asarray(model_actions)
    if (
        state.shape != (32,)
        or actions.ndim != 2
        or actions.shape[-1] != 32
        or len(actions) == 0
        or not np.isfinite(actions).all()
        or not np.isfinite(state).all()
    ):
        raise ValueError("Expected padded model arrays")
    raw = actions[:, :14].copy()
    if kind == "cobot":
        raw[:, ARM] += state[:14][ARM]
        return raw
    if kind == "panda":
        return swap_osc(raw)
    raise ValueError(kind)


def letterbox(rgb):
    from PIL import Image

    image = Image.fromarray(rgb)
    ratio = 224 / max(image.size)
    w, h = (max(1, round(v * ratio)) for v in image.size)
    result = Image.new("RGB", (224, 224))
    result.paste(
        image.resize((w, h), Image.Resampling.BILINEAR),
        ((224 - w) // 2, (224 - h) // 2),
    )
    return np.asarray(result)


def _names(kind):
    if kind == "cobot":
        q = [
            f"{p}_{j}"
            for p in ("fl", "fr")
            for j in [*(f"joint{x}" for x in range(1, 7)), "gripper_width"]
        ]
        return q, list(q)
    q = [
        f"robot{i}_{j}"
        for i in (1, 0)
        for j in [*(f"joint{x}" for x in range(1, 8)), "gripper_width"]
    ]
    u = [
        f"robot{i}_{j}"
        for i in (1, 0)
        for j in ("dx", "dy", "dz", "drot_x", "drot_y", "drot_z", "gripper_command")
    ]
    return q, u


def _features(names, actions, sizes):
    out = {
        "observation.state": dict(
            dtype="float32", shape=(len(names),), names=list(names)
        ),
        "action": dict(dtype="float32", shape=(len(actions),), names=list(actions)),
    }
    for name, (width, height) in sizes.items():
        out["observation.images." + name] = dict(
            dtype="image",
            shape=(3, height, width),
            names=["channels", "height", "width"],
        )
    return out


def _take(dataset, rows, *, dtype=None):
    """Gather increasing ordinals with bounded reads, avoiding large HDF5 point selections."""
    out = np.empty(
        (len(rows), *dataset.shape[1:]), dtype=dataset.dtype if dtype is None else dtype
    )
    start = 0
    while start < len(rows):
        first = int(rows[start])
        end = int(np.searchsorted(rows, first + 4096))
        block = dataset[first : int(rows[end - 1]) + 1]
        out[start:end] = block[rows[start:end] - first]
        start = end
    return out


def _causal_rows(samples, commands, num_segments):
    """Join on the next source ordinal inside each reset boundary."""
    rows = samples["source"][:].astype(np.int64, copy=False)
    n = len(commands["source"])
    require(
        len(rows) and np.all(np.diff(rows) > 0) and rows[0] >= 0 and rows[-1] < n,
        "Invalid sample source positions",
    )
    segments = samples["segment"][:].astype(np.int64, copy=False)
    require(
        np.array_equal(_take(commands["source"], rows), rows)
        and np.array_equal(
            _take(commands["control_id"], rows), samples["control_id"][:]
        )
        and np.array_equal(_take(commands["segment"], rows), segments),
        "Observation has no matching host command",
    )
    # A terminal sample has no causal label. Never borrow the next episode's first action.
    candidates = np.flatnonzero(rows + 1 < n)
    same = _take(commands["segment"], rows[candidates] + 1) == segments[candidates]
    keep = candidates[same]
    ids = rows[keep] + 1
    require(
        len(keep) > 0
        and np.array_equal(np.unique(segments[keep]), np.arange(num_segments)),
        "Each segment needs a sample followed by a command. Record a longer segment.",
    )
    require(
        np.array_equal(_take(commands["source"], ids), ids),
        "Missing next command within the segment",
    )
    return keep, rows[keep], ids, np.bincount(segments[keep]).tolist()


def _causal_observations(samples, commands, keep, ids):
    """Check the exact pre-state before casting each block for the loader."""
    state, clock = samples["q"], samples["time"]
    pre, begin = commands["pre_q"], commands["begin"]
    q = np.empty((len(keep), *state.shape[1:]), dtype=np.float32)
    t = np.empty(len(keep), dtype=clock.dtype)
    for start in range(0, len(keep), 4096):
        block = slice(start, start + 4096)
        observed = _take(state, keep[block])
        recorded = _take(pre, ids[block])
        if not np.array_equal(observed, recorded):
            row, column = divmod(
                int(np.argmax(observed != recorded)), observed.shape[1]
            )
            i = start + row
            raise RowError(
                "Observation does not precede the linked command at "
                f"sample {keep[i]}, command source {ids[i]}, state axis {column}. "
                f"Sample {observed[row, column]:.17g}, command pre-state {recorded[row, column]:.17g}",
                "commands",
                ids[i],
                "pre_q",
            )
        q[block] = observed
        t[block] = _take(clock, keep[block])
        matches = np.isclose(t[block], _take(begin, ids[block]), rtol=0, atol=1e-7)
        if not matches.all():
            i = start + int(np.argmax(~matches))
            raise RowError(
                f"Command time mismatch at sample {keep[i]}, command source {ids[i]}",
                "commands",
                ids[i],
                "begin",
            )
    return q, t


def _legacy_arrays(f, kind, n):
    # For Panda the clock is a view into the entire MuJoCo state matrix.
    # Copy it out per block so earlier, much wider matrices can be released.
    q = np.empty((n, 16 if kind == "panda" else 14), dtype=np.float32)
    u = np.empty((n, 14), dtype=np.float32)
    t = np.empty(n, dtype=np.float64)
    for i, state, action, times in legacy_blocks(f, kind, n):
        block = slice(i, i + len(state))
        q[block], u[block], t[block] = state, action, times
    return q, u, t


def _inspect_source(path, state_only):
    if path.is_dir() and not (path / "render.json").is_file() and not state_only:
        raise ValueError(
            "Choose a completed render for RGB export, or pass --state-only for a recording"
        )
    # State-only export still checks the entire trajectory, but needs no camera files.
    return inspect(path, images=False) if state_only else inspect(path)


def _source(path, legacy, *, state_only=False, task=None):
    return _from_report(
        path, _inspect_source(path, state_only), legacy, state_only, task
    )


@contextmanager
def _from_report(path, report, legacy, state_only, task):
    n = report["frames"]
    if path.is_dir():
        from contextlib import ExitStack
        from .adapters.isaac.desk import VERSION
        from .adapters.isaac.handover import PROFILE as HANDOVER
        from .render import version_path, RIGID, PORTABLE
        from .episode import metadata

        require(not legacy, "--legacy-post-update is only for native Cobot RGB files")
        require(
            not state_only or not (path / "render.json").is_file(),
            "For --state-only select the original recording directory",
        )
        root = None if state_only else version_path(path)
        if root is not None:
            require(
                root.name == report.get("render_id"),
                "Active render changed during inspection. Retry the export.",
            )
        episode = path if state_only else root / "episode"
        m = metadata(episode, verify=False)
        require(
            m["episode_id"] == report["episode_id"],
            "Recording changed during inspection",
        )
        scene = m["scene"]
        kinds = {
            VERSION: "desk",
            HANDOVER: "panda_handover",
            RIGID: "isaac_rigid",
            PORTABLE: "isaac_portable",
            PANDA_MODEL: "panda_osc",
            "mujoco_qpos_v1": "mujoco_qpos",
        }
        require(
            scene["backend"] in ("isaac", "robosuite", "mujoco")
            and not scene.get("diagnostic")
            and not scene.get("synthetic"),
            "Choose a production Isaac, robosuite or MuJoCo recording",
        )
        kind = kinds.get(
            scene["profile"],
            "isaac_host" if scene["backend"] == "isaac" else "mujoco_host",
        )
        require(
            state_only
            or (
                kind not in ("isaac_host", "mujoco_host")
                and (
                    kind != "mujoco_qpos"
                    or (
                        scene.get("integration") and scene["capabilities"].get("render")
                    )
                )
            ),
            "No registered image export for this profile",
        )
        require(
            n > 1 and not report["missing_ticks"] and not report["missed"],
            "Use consecutive controls with no missing samples",
        )
        task_label = task if task is not None else scene.get("task")
        require(
            isinstance(task_label, str) and task_label.strip(),
            "Supply a task description with --task",
        )
        fps = m["plan"]["requested"]["record_hz"]
        base = scene["clock"]["hz"]
        require(
            float(fps).is_integer()
            and abs(base / fps - round(base / fps)) < 1e-6
            and not scene["clock"].get("variable"),
            "Fixed-FPS export needs a uniform integer sample rate dividing the control rate",
        )
        with ExitStack() as stack:
            f = stack.enter_context(h5py.File(episode / "trajectory.hdf5", "r"))
            s, c = f["samples"], f["commands"]
            keep, sources, ids, lengths = _causal_rows(s, c, len(m["segments"]))
            q, t = _causal_observations(s, c, keep, ids)
            streams = None
            views = []
            if root is not None:
                v = stack.enter_context(h5py.File(root / "images.hdf5", "r"))
                streams = v["observations/images"]
                views = json.loads((root / "index.json").read_text(encoding="utf-8"))[
                    "recipe"
                ]["cameras"]
                require(
                    views and {x["id"] for x in views} == set(report["cameras"]),
                    "Camera registry differs from the verified image streams",
                )
            info = dict(
                kind=kind,
                contract=scene["profile"],
                backend=scene["backend"],
                units=scene["units"],
                resolutions={spec["id"]: spec["resolution"] for spec in views},
                task=task_label,
                phase="post-step observation, next full-rate control by exact source ID",
                action_semantics=scene.get("controller", "host"),
                state_names=scene["joints"],
                action_names=scene["action_names"],
                cameras=[v["id"] for v in views],
                source_rows=keep.tolist(),
                episode_lengths=lengths,
                command_ids=_take(c["control_id"], ids).tolist(),
                observation_sources=sources.tolist(),
                command_sources=ids.tolist(),
                omitted_terminal=n - len(keep),
                fps=int(fps),
                control_hz=base,
                state_only=state_only,
                render_id=report.get("render_id"),
                sha256=m["trajectory_sha256"],
                limitation=f"One {base:g} Hz command at each sampled observation. Intermediate commands remain in the source episode.",
            )
            yield (
                info,
                q,
                _take(c["action"], ids, dtype=np.float32),
                t,
                streams,
                None,
            )
        return
    require(
        not state_only and task is None,
        "Use --state-only and --task only with Sim2Hand episodes",
    )
    kind = report["profile"]
    require(
        report["format"] in COBOT_RGB or report["contract"] == PANDA_MODEL,
        "Select a supported native RGB episode",
    )
    require(
        kind != "cobot" or legacy,
        "Cobot is sparse post-update data. Acknowledge this with --legacy-post-update.",
    )
    require(
        kind == "cobot" or not legacy,
        "--legacy-post-update is only for native Cobot RGB files",
    )
    require(report["task"].strip(), "Missing recorded task")
    with h5py.File(path, "r") as f:
        if report["format"] == COBOT_RGB[-1]:
            synced = f.attrs.get("replay_state_sync_verified")
            require(
                isinstance(synced, (bool, np.bool_, int, np.integer)) and synced == 1,
                "Missing v3 state sync evidence",
            )
        q, u, t = _legacy_arrays(f, kind, n)
        names, actions = _names(kind)
        fps = 5 if kind == "cobot" else 20
        require(report["nominal_fps"] == fps, "Unexpected native sample rate")
        native = f["data/demo_0/actions"] if kind == "panda" else f["action"]
        require(np.ptp(q, axis=0).max() > 1e-5, "No measurable motion")
        info = dict(
            kind=kind,
            contract=report["contract"],
            fps=fps,
            task=report["task"],
            phase=report["phase"],
            action_semantics=report["action_semantics"],
            state_names=names,
            action_names=actions,
            cameras=list(CAMERAS),
            resolutions={name: [320, 240] for name in CAMERAS},
            sha256=digest(path),
            source_rows=list(range(n)),
            omitted_terminal=0,
            limitation="Sparse commands retain their original pairing. Check control timing before training."
            if kind == "cobot"
            else "Pre-step observation, model order robot1 then robot0",
        )
        yield (
            info,
            q,
            u,
            t,
            f["observations/images"],
            native,
        )


def _time_error(info, sample, message):
    if info.get("kind") in ("panda", "cobot"):
        field = "sim_time" if info["kind"] == "cobot" else "data/demo_0/states"
        return RowError(message, "legacy", sample, field)
    return RowError(message, "samples", sample, "time")


def _validated_episodes(info, q, u, t):
    require(
        np.isfinite(q).all() and np.isfinite(u).all(),
        "Non-finite float32 state or command",
    )
    episodes = list(_episodes(info, len(q)))
    fps = info["fps"]
    # Isaac may advance a double-precision clock by a float32 physics step.
    # Its constant rate error accumulates, while local jitter must stay small.
    rate_error = np.finfo(np.float32).eps / 2 if info.get("backend") == "isaac" else 0
    for segment, start, end in episodes:
        relative = t[start:end] - t[start]
        regular = np.isclose(
            relative,
            np.arange(end - start) / fps,
            rtol=rate_error,
            atol=1e-5,
        )
        regular[1:] &= np.isclose(
            np.diff(relative), 1 / fps, rtol=rate_error, atol=2e-5
        )
        if not regular.all():
            sample = info["source_rows"][start + int(np.argmax(~regular))]
            raise _time_error(
                info,
                sample,
                "Non-uniform timestamps cannot be relabelled as fixed FPS "
                f"(segment {segment}, sample {sample})",
            )
        # The pinned loader reads float32 seconds and checks adjacent times
        # within each episode. Test this before writing even one image.
        stored = relative.astype(np.float32)
        fits = np.abs(stored.astype(np.float64) - relative) < LOADER_TIME_TOLERANCE_S
        fits[1:] &= np.abs(np.diff(stored) - 1 / fps) <= LOADER_TIME_TOLERANCE_S
        if not fits.all():
            sample = info["source_rows"][start + int(np.argmax(~fits))]
            raise _time_error(
                info,
                sample,
                "LeRobot float32 timestamps lose precision at "
                f"segment {segment}, sample {sample} ({fps} Hz). "
                "Use shorter episodes with a new segment at each reset.",
            )
    return episodes


def check_export(path, *, legacy_post_update=False, state_only=False, task=None):
    """Inspect the exact input rows for a proposed export without importing LeRobot."""
    path = Path(path).resolve()
    report = _inspect_source(path, state_only)
    with _from_report(path, report, legacy_post_update, state_only, task) as (
        info,
        q,
        u,
        t,
        _,
        _,
    ):
        episodes = _validated_episodes(info, q, u, t)
        report["export_check"] = dict(
            status="Source checks passed. Loader not run.",
            target="lerobot==" + LOADER_VERSION,
            loader_verified=False,
            task=info["task"],
            phase=info["phase"],
            state_only=state_only,
            frames=len(q),
            fps=info["fps"],
            episodes=len(episodes),
            episode_lengths=[end - start for _, start, end in episodes],
            omitted_terminal=info["omitted_terminal"],
            state_dim=q.shape[1],
            action_dim=u.shape[1],
            cameras=info["resolutions"],
            rgb_images=len(q) * len(info["cameras"]),
            limitation=info["limitation"],
        )
    return report


def _loader():
    try:
        version = importlib.metadata.version("lerobot")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            "Use the isolated optional LeRobot environment in docs/integration.md"
        ) from exc
    require(
        version == LOADER_VERSION,
        f"Use lerobot=={LOADER_VERSION} for this versioned writer",
    )
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    return LeRobotDataset


def _image(streams, name, k, info):
    return decode(
        streams[name][info["source_rows"][k]], tuple(info["resolutions"][name])
    )


def _episodes(info, n):
    start = 0
    for segment, length in enumerate(info.get("episode_lengths", [n])):
        yield segment, start, start + length
        start += length
    require(start == n, "Missing rows at episode boundary")


def _feature_axis(value, expected):
    """LeRobot 0.3.3 stores a width-one vector as an Arrow scalar."""
    if expected[-1] == 1 and value.shape == expected[:-1]:
        return value[..., None]
    require(value.shape == expected, f"Loader shape {value.shape}, expected {expected}")
    return value


def _verify(dataset, info, q, u, t, streams, native):
    n = len(q)
    kind = info["kind"]
    require(len(dataset) == n, "Target loader length changed")
    for field, labels in (
        ("observation.state", "state_names"),
        ("action", "action_names"),
    ):
        require(
            dataset.features[field]["names"] == info[labels],
            f"Loader changed the {field} names or order",
        )
    jump = (
        int(np.argmax(np.linalg.norm(np.diff(u, axis=0), axis=1))) + 1 if n > 1 else 0
    )
    chosen = []
    for episode, start, end in _episodes(info, n):
        points = {
            start,
            (start + end) // 2,
            end - 1,
            max(start, end - HORIZON),
            max(start, end - 2),
        }
        if start <= jump < end:
            points.add(jump)
        if native is None and end - start <= 128:
            points = range(start, end)
        chosen.extend((k, episode, start, end) for k in sorted(points))
    results = []
    for k, episode, start, end in chosen:
        item = dataset[k]
        ids = np.arange(k, k + HORIZON)
        expected = np.minimum(ids, end - 1)
        state = _feature_axis(item["observation.state"].numpy(), (q.shape[1],))
        action = _feature_axis(item["action"].numpy(), (HORIZON, u.shape[1]))
        pads = item["action_is_pad"].numpy()
        require(
            item["frame_index"].item() == k - start
            and item["episode_index"].item() == episode,
            "Loader row/episode mismatch",
        )
        require(
            np.array_equal(state, q[k]) and np.array_equal(action, u[expected]),
            f"State or command differs from the source at row {k}",
        )
        require(np.array_equal(pads, ids >= end), f"Incorrect boundary mask at {k}")
        require(item["task"] == info["task"], "Wrong task")
        dt = abs(item["timestamp"].item() - (t[k] - t[start]))
        require(dt < LOADER_TIME_TOLERANCE_S, f"Timestamp mismatch at {k}")
        error = 0.0
        if native is not None:
            p, b = model_arrays(kind, state, action)
            restored = native_actions(kind, p, b)
            require(
                np.count_nonzero(b[:, 14:]) == 0
                and np.count_nonzero(p[len(state) :]) == 0,
                "Invalid model padding",
            )
            require(
                np.array_equal(action[:, [6, 13]], b[:, [6, 13]]),
                "Gripper converted to a delta",
            )
            reference = native[k : min(k + HORIZON, n)]
            error = float(abs(restored[~pads] - reference).max())
            require(error < 2e-6, "Model inverse differs from native commands")
        for name in info["cameras"]:
            decoded = item["observation.images." + name].numpy()
            rgb = (decoded.transpose(1, 2, 0) * 255).round().astype(np.uint8)
            require(
                np.array_equal(rgb, _image(streams, name, k, info)),
                f"Loader changed {name} pixels at {k}",
            )
            require(letterbox(rgb).shape == (224, 224, 3), "Resize failure")
        results.append(
            dict(
                row=k,
                episode=episode,
                valid=int((~pads).sum()),
                mask=pads.tolist(),
                max_inverse_error=error,
                time_error_s=float(dt),
                rgb_matches=len(info["cameras"]),
            )
        )
    return results


@contextmanager
def _staged_dataset(out):
    # The writer creates the dataset root. Its parent is ours alone, even if
    # the writer aborts mid-image or verification rejects a completed table.
    with TemporaryDirectory(prefix=".s2h-export-", dir=out.parent) as temp:
        staging = Path(temp) / "dataset"
        yield staging
        if out.exists() or out.is_symlink():
            raise FileExistsError("Choose a fresh dataset root")
        os.rename(staging, out)


@contextmanager
def _readback_cache(folder):
    """Only the dedicated command redirects the Arrow copy made by load_dataset."""
    if folder is None:
        yield
        return
    # LeRobot 0.3.3 has no cache_dir argument. Keep its actual loader and
    # restore the datasets setting as soon as the constructor returns.
    from datasets import config

    original = config.HF_DATASETS_CACHE
    try:
        config.HF_DATASETS_CACHE = folder
        yield
    finally:
        config.HF_DATASETS_CACHE = original


def export_lerobot(
    path, out, *, legacy_post_update=False, state_only=False, task=None, _cli=False
):
    """Write one local dataset, with a separate episode for each segment."""
    path = Path(path).resolve()
    if Path(out).is_symlink():
        raise FileExistsError("Choose a fresh dataset root")
    out = Path(out).resolve()
    if (
        out.exists()
        or out == path
        or path.is_relative_to(out)
        or out.is_relative_to(path)
    ):
        raise FileExistsError("Choose a fresh dataset root")
    out.parent.mkdir(exist_ok=True, parents=True)
    with (
        _source(path, legacy_post_update, state_only=state_only, task=task) as (
            info,
            q,
            u,
            t,
            streams,
            native,
        ),
        _staged_dataset(out) as staging,
    ):
        episodes = _validated_episodes(info, q, u, t)
        Loader = _loader()
        repo_id = "local/sim2hand_" + info["kind"]
        fps = info["fps"]
        features = _features(
            info["state_names"], info["action_names"], info["resolutions"]
        )
        ds = Loader.create(
            repo_id,
            fps,
            features,
            root=staging,
            robot_type=info["kind"],
            use_videos=False,
        )
        for _, start, end in episodes:
            for k in range(start, end):
                frame = {"observation.state": q[k], "action": u[k]}
                for name in info["cameras"]:
                    frame["observation.images." + name] = _image(streams, name, k, info)
                ds.add_frame(frame, task=info["task"], timestamp=float(t[k] - t[start]))
            ds.save_episode()
            # The pinned writer embeds the image bytes in Parquet but keeps
            # its intermediate PNGs. Read back without them to prove portability.
            if info["cameras"]:
                shutil.rmtree(staging / "images")
            if end < len(q):
                # The next episode uses meta.total_frames for global IDs.
                # Do not hold all prior image tables in RAM while recording it.
                ds.hf_dataset = ds.create_hf_dataset()
        del ds
        info.update(
            repo_id=repo_id,
            t0_s=float(t[0]),
            episode_starts_s=[float(t[a]) for _, a, _ in episodes],
            loader="LeRobotDataset",
            horizon=HORIZON,
            versions={
                name: importlib.metadata.version(name)
                for name in (
                    "lerobot",
                    "datasets",
                    "torch",
                    "torchvision",
                    "h5py",
                    "numpy",
                    "Pillow",
                    "pyarrow",
                )
            },
        )
        if native is not None:
            info["adapter"] = dict(
                resize="224x224 RGB, aspect-ratio preserved with black padding",
                width=32,
                adapt_to_pi=False,
                delta_mask=ARM.tolist() if info["kind"] == "cobot" else [False] * 14,
                evidence="internal transform check; OpenPI loader not run",
            )
        write_json(staging / "s2h-source.json", info)
        with _readback_cache(staging.parent / "cache" if _cli else None):
            dataset = Loader(
                repo_id,
                root=staging,
                delta_timestamps={"action": [k / fps for k in range(HORIZON)]},
            )
        try:
            proof = _verify(dataset, info, q, u, t, streams, native)
        finally:
            del dataset
        result = dict(
            checked=proof,
            frames=len(q),
            episodes=len(episodes),
            fps=fps,
            kind=info["kind"],
            loader="lerobot==" + LOADER_VERSION,
            status="target loader round-trip passed",
            limitation=info["limitation"],
        )
        write_json(staging / "s2h-proof.json", result)
    return result
