"""Causal action windows with history at control rate or recorded frame rate."""

from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import re
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

import h5py
import numpy as np
from numpy.lib import format as npy

from .episode import inspect_episode, metadata
from .inspect import dataset, require
from .scenes import new_folder
from .storage import digest, write_json

_PHASE = "pre-command observation / post-step sample"
_MATCH = "Frame source does not match transition rows"
_INPUT = "Use a recording, merged render, transitions.npz or trajectory.npz"
_CHUNK = 4 * 1024**2


def parse_holdout(value, *, maximum=2**63 - 1):
    """Normalize a single ID, a list of whole episodes or a percentage."""
    error = "Use episode IDs such as 1,3 or a whole percentage from 1% to 99%"
    if type(value) is int:
        require(0 <= value <= maximum, error)
        return value
    require(isinstance(value, str) and 0 < len(value) <= 16384, error)
    value = value.strip()
    if re.fullmatch(r"[1-9][0-9]?%", value):
        return value
    parts = [item.strip() for item in value.replace("，", ",").split(",")]
    require(all(re.fullmatch("[0-9]{1,19}", item) for item in parts), error)
    ids = sorted(map(int, parts))
    require(len(set(ids)) == len(ids) and ids[-1] <= maximum, error)
    return ids[0] if len(ids) == 1 else ",".join(map(str, ids))


def evaluation_ids(holdout, eligible):
    if holdout is None:
        return []
    # Rank IDs independently of window counts, input order and RNG versions.
    # Short episodes with no complete windows belong to neither split.
    eligible = set(map(int, eligible))
    error = "Choose a --holdout with windows in both splits"
    require(len(eligible) >= 2, error)
    if isinstance(holdout, str) and holdout.endswith("%"):
        rounded = (len(eligible) * int(holdout[:-1]) + 50) // 100
        count = min(len(eligible) - 1, max(1, rounded))

        def rank(key):
            return sha256(f"s2h.holdout.v1/{key}".encode("ascii")).digest(), key

        return sorted(sorted(eligible, key=rank)[:count])
    selected = [holdout] if type(holdout) is int else list(map(int, holdout.split(",")))
    require(set(selected) < eligible, error)
    return selected


def add_arguments(parser):
    parser.add_argument(
        "path", type=Path, help="Recording directory, transitions.npz or trajectory.npz"
    )
    parser.add_argument(
        "--history", type=int, default=3, help="Observations ending at t (default 3)"
    )
    parser.add_argument(
        "--horizon", type=int, default=8, help="Actions starting at t (default 8)"
    )
    parser.add_argument(
        "--holdout",
        metavar="IDS_OR_PERCENT",
        help="Reserve whole episodes by ID (3 or 1,3) or percentage (20%%). Default all training",
    )
    parser.add_argument(
        "--image-history",
        action="store_true",
        help="Count history in recorded frames. Start each target at the first control after a frame",
    )
    parser.add_argument(
        "--frames",
        type=Path,
        help="Match transitions to the same recording or trajectory.npz",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="New folder for windows.npz and windows.json. Omit to preview",
    )
    parser.add_argument("--json", action="store_true", help="Print summary as JSON")


def run(args):
    info = windows(
        args.path,
        history=args.history,
        horizon=args.horizon,
        holdout=args.holdout,
        image_history=args.image_history,
        frames=args.frames,
        out=args.out,
    )
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        print(f"Train {info['train']} · Evaluation {info['evaluation']}")
        print(
            "Observation", info["observation_shape"], "-> Action", info["action_shape"]
        )
        if args.holdout is None:
            print(
                "Training only. Use --holdout 3,5 or --holdout 20% to reserve whole episodes."
            )
        else:
            ids = info["evaluation_episodes"]
            print("Evaluation episodes", ids[:20], "..." if len(ids) > 20 else "")
        if args.out:
            print(args.out / "windows.npz")
        else:
            ids = [e["id"] for e in info["episodes"] if e["windows"]]
            print("Episodes with windows", ids[:20], "..." if len(ids) > 20 else "")
            print("Preview only. Add --out NEW_DIR to save.")
    return 0


@dataclass
class _Trace:
    observation: object
    action: object
    episode: np.ndarray
    step: np.ndarray
    # edges[i] is true only if row i+1 follows row i without a break.
    edges: np.ndarray
    valid: np.ndarray
    samples: np.ndarray
    info: dict


def _ids(x, n, field, *, minimum=0):
    require(
        x.shape == (n,)
        and x.dtype.kind in "iu"
        and (x >= minimum).all()
        and (not n or int(x.max()) <= np.iinfo(np.int64).max),
        f"Expected integer {field} IDs for every row",
    )
    return x.astype(np.int64, copy=False)


def _vectors(x, n, field):
    require(
        x.ndim == 2 and x.shape[0] == n and x.shape[1] > 0 and x.dtype.kind in "iuf",
        f"Expected a numeric {field} vector per row",
    )
    return x


def _header(stream, member):
    name = member.filename
    reader = {
        (1, 0): npy.read_array_header_1_0,
        (2, 0): npy.read_array_header_2_0,
    }.get(npy.read_magic(stream))
    require(reader, "Expected numeric NPY v1 or v2 columns")
    shape, fortran, dtype = reader(stream)
    require(
        dtype.kind in "buif" and 1 <= len(shape) <= 4 and all(x >= 0 for x in shape),
        f"Expected numeric column {name}",
    )
    size = prod(shape) * dtype.itemsize
    require(
        stream.tell() + size == member.file_size,
        f"Invalid NPZ length for {name}",
    )
    return shape, fortran, dtype, size


def _load_npz(path):
    # Validate the NPY header against the *actual member length* before allocating.
    # Never extract filenames, deserialize Python objects or implicitly load sidecars.
    arrays = {}
    used = 0
    with ZipFile(path) as z:
        require(len(z.infolist()) <= 256, "Too many NPZ columns")
        for member in z.infolist():
            name = member.filename.removesuffix(".npy")
            require(
                name
                and member.filename == name + ".npy"
                and "/" not in name
                and "\\" not in name
                and name not in arrays,
                "Invalid or duplicate NPZ column",
            )
            with z.open(member) as stream:
                _, _, _, size = _header(stream, member)
                used += size
                require(
                    used <= 1024**3,
                    "NPZ exceeds 1 GiB uncompressed. Use the recording directory or smaller files",
                )
            arrays[name] = None
        # Extract only the fields needed by this algorithm, even for large visual logs.
        for key in arrays:
            if (
                "commands_action" in arrays
                and key.startswith("samples_")
                and key.removeprefix("samples_")
                not in {
                    "q",
                    "source",
                    "segment",
                    "control_id",
                    "time",
                    "tick",
                    "physics_step",
                    "sample_id",
                    "missed",
                }
            ):
                continue
            with z.open(key + ".npy") as f:
                arrays[key] = npy.read_array(f, allow_pickle=False)
    return arrays


def _flags(x, n):
    require(
        x.shape == (n,) and x.dtype.kind == "b",
        "Expected one boolean end flag per transition",
    )
    return x


def _transitions(a, info):
    n = len(a["action"])
    require(n > 0, "Empty transitions")
    action = _vectors(a["action"], n, "action")
    valid = np.ones(n, dtype=bool)
    edges = valid[:-1].copy()
    if "episode" in a or "step" in a or "observation" in a:
        ep, step = (_ids(a[k], n, k) for k in ("episode", "step"))
        end = _flags(a["terminated"], n) | _flags(a["truncated"], n)
        names = ["observation"]
        if "desired_goal" in a or "achieved_goal" in a:
            names.extend(["achieved_goal", "desired_goal"])
        fields = []
        for key in names:
            values = _vectors(a[key], n, key)
            fields.append(values)
            if "next_" + key in a:
                nxt = a["next_" + key]
                require(
                    nxt.shape == values.shape and np.isfinite(nxt).all(),
                    "Invalid next_" + key,
                )
                edges &= (nxt[:-1] == values[1:]).all(axis=1)
        edges &= ~end[:-1]
        if "seed" in a:
            seeds = _ids(a["seed"], n, "seed")
            edges &= seeds[:-1] == seeds[1:]
    else:
        # Control Suite and robosuite store an initial observation then N results.
        names = sorted(k for k in a if k.startswith("obs_"))
        require(
            names and (("done" in a) != ("step_type" in a)),
            "Expected episode, step, observation and action arrays",
        )
        fields = []
        for key in names:
            x = a[key]
            require(
                x.ndim in (1, 2)
                and len(x) == n + 1
                and x.size > 0
                and np.isfinite(x).all(),
                "Expected N+1 vector observations for " + key,
            )
            fields.append(x[:-1].reshape(n, -1))
        if "done" in a:
            require(
                not _flags(a["done"], n)[:-1].any(),
                "Expected a single robosuite episode",
            )
        else:
            kind = _ids(a["step_type"], n + 1, "step_type")
            require(
                kind[0] == 0 and (kind[1:-1] == 1).all() and kind[-1] in (1, 2),
                "Expected a single Control Suite episode",
            )
        ep, step = np.zeros(n, np.int64), np.arange(n, dtype=np.int64)
    info["features"] = {k: x.shape[1] for k, x in zip(names, fields)}
    obs = fields[0] if len(fields) == 1 else np.column_stack(fields)
    require(
        np.isfinite(obs).all() and np.isfinite(action).all(),
        "Non-finite observation or action",
    )
    edges &= (ep[:-1] == ep[1:]) & (np.diff(step) == 1)
    return _Trace(obs, action, ep, step, edges, valid, np.empty(0, np.int64), info)


def _trajectory(get, info):
    action = get("commands_action")
    n = len(action)
    require(n > 0, "Empty commands")
    _vectors(action, n, "action")
    pre = _vectors(get("commands_pre_q"), n, "pre_q")
    post = get("commands_post_q")
    sample_q = get("samples_q")
    m = len(sample_q)
    require(
        0 < m <= n and post.shape == pre.shape and sample_q.shape == (m, pre.shape[1]),
        "Inconsistent trajectory dimensions",
    )

    def column(name, count=n):
        x = get(name)[:]
        if name in ("commands_time", "commands_begin", "samples_time"):
            require(
                x.shape == (count,) and x.dtype.kind == "f" and np.isfinite(x).all(),
                f"Invalid simulation times in {name}",
            )
            return x
        return _ids(x, count, name, minimum=-1 if "physics" in name else 0)

    require(
        np.array_equal(column("commands_source"), np.arange(n)),
        "Unexpected global command rows",
    )
    rows = column("samples_source", m)
    require(
        rows[-1] < n
        and (np.diff(rows) > 0).all()
        and np.array_equal(column("samples_sample_id", m), np.arange(m)),
        "Invalid global sample rows",
    )
    ep = column("commands_segment")
    step = column("commands_control_id")
    require((np.diff(ep) >= 0).all(), "Recording segments must be ordered")
    edges = (ep[:-1] == ep[1:]) & (np.diff(step) == 1)
    valid = np.ones(n, dtype=bool)
    for key in ("segment", "control_id", "tick", "time", "physics_step"):
        x = (
            ep
            if key == "segment"
            else step
            if key == "control_id"
            else column("commands_" + key)
        )
        require(
            np.array_equal(x[rows], column("samples_" + key, m)),
            "Sample phase mismatch in " + key,
        )
        if key in ("segment", "control_id"):
            continue
        start = column(
            {
                "tick": "commands_begin_tick",
                "time": "commands_begin",
                "physics_step": "commands_begin_physics",
            }[key]
        )
        edges &= start[1:] == x[:-1]
        if key == "tick":
            valid &= x - start == 1
        elif key == "physics_step":
            require(
                (((x == -1) & (start == -1)) | ((start >= 0) & (x > start))).all(),
                "Invalid physics interval",
            )
        else:
            require((x > start).all(), "Invalid command interval")
    valid[rows[column("samples_missed", m) > 0]] = False
    for lo in range(0, n, 2048):
        hi = min(n, lo + 2048)
        pre_q, post_q = pre[lo:hi], post[lo:hi]
        require(
            all(
                x.dtype.kind in "iuf" and np.isfinite(x).all()
                for x in (pre_q, post_q, action[lo:hi])
            ),
            "Non-finite command state or action",
        )
        if lo:
            edges[lo - 1] &= np.array_equal(post[lo - 1], pre_q[0])
        edges[lo : hi - 1] &= (post_q[:-1] == pre_q[1:]).all(axis=1)
        i, j = np.searchsorted(rows, [lo, hi])
        require(
            np.array_equal(post_q[rows[i:j] - lo], sample_q[i:j]),
            "Sample state phase mismatch",
        )
    return _Trace(pre, action, ep, step, edges, valid, rows, info)


def _source(path, stack):
    require(path.exists(), _INPUT)
    if (
        path.is_dir()
        and (path / "render.json").is_file()
        and not (path / "manifest.json").exists()
    ):
        from .render import version_path

        require(not (path / "render.json").is_symlink(), "Use a local render reference")
        episode = version_path(path.resolve()) / "episode"
        require(episode.resolve() == episode, "Use a self-contained rendered recording")
        path = episode
    if path.is_dir():
        require(
            (path / "manifest.json").is_file() and (path / "trajectory.hdf5").is_file(),
            _INPUT,
        )
        require(
            all(
                not (path / file).is_symlink()
                for file in ("manifest.json", "trajectory.hdf5")
            ),
            "Use a self-contained recording",
        )
        f = stack.enter_context(h5py.File(path / "trajectory.hdf5", "r"))
        for group in ("commands", "samples", "initial", "final"):
            require(
                isinstance(f.get(group, getlink=True), h5py.HardLink)
                and isinstance(f[group], h5py.Group),
                "Missing or external " + group,
            )
            for key in f[group]:
                dataset(f, group + "/" + key)
        report = inspect_episode(path, images=False)
        require(
            report["phase"] == _PHASE,
            "Expected pre-command observations and post-step samples",
        )
        meta = metadata(path, verify=False)
        info = {
            k: report[k]
            for k in (
                "backend",
                "profile",
                "episode_id",
                "cameras",
                "synthetic",
                "joints",
                "units",
                "action_names",
            )
        }
        info.update(
            kind="recording",
            sha256=meta["trajectory_sha256"],
            control_hz=meta["scene"]["clock"]["hz"],
            record_hz=report["nominal_fps"],
        )
        return _trajectory(lambda name: f[name.replace("_", "/", 1)], info)
    require(path.is_file() and path.suffix.lower() == ".npz", _INPUT)
    arrays = _load_npz(path)
    numeric = "commands_action" in arrays
    info = dict(kind="trajectory" if numeric else "transitions", sha256=digest(path))
    if numeric:
        return _trajectory(arrays.__getitem__, info)
    return _transitions(arrays, info)


def _match(data, frames):
    require(
        data.info["kind"] == "transitions" and frames.info["kind"] != "transitions",
        "Use --frames only with transitions.npz",
    )
    require(
        np.array_equal(data.episode, frames.episode)
        and np.array_equal(data.step, frames.step)
        and frames.action.shape == data.action.shape,
        _MATCH,
    )
    for lo in range(0, len(data.step), 2048):
        part = slice(lo, lo + 2048)
        require(np.array_equal(data.action[part], frames.action[part]), _MATCH)
    data.edges &= frames.edges
    data.valid &= frames.valid
    data.samples = frames.samples
    data.info["frames"] = frames.info
    data.info["match"] = (
        "Exact episode, step and action values. Transition files do not verify scene identity."
    )


def _centers(data, history, horizon, image_history=False):
    data.edges &= data.valid[:-1] & data.valid[1:]
    # Count forbidden interior edges with a prefix sum, without building N x H masks.
    length = history + horizon - 1
    require(
        length <= len(data.step), "No complete window. Reduce --history or --horizon"
    )
    prefix = np.zeros(len(data.step), dtype=np.int64)
    np.cumsum(~data.edges, out=prefix[1:])
    if image_history:
        # A frame at row k shows the POST state of command k. Predict from
        # k + 1. Validate *every* intervening command, including unsampled ones.
        require(len(data.samples) > 0, "Image history needs a recording or --frames")
        targets = data.samples[history - 1 :] + 1
        targets = targets[targets <= len(data.step) - horizon]
        start = data.samples[: len(targets)]
        centers = targets[prefix[targets + horizon - 1] == prefix[start]]
        require(
            len(centers) > 0, "No complete frame window. Reduce --history or --horizon"
        )
        return centers
    first = np.flatnonzero(
        (prefix[length - 1 :] == prefix[: len(prefix) - length + 1])
        & data.valid[length - 1 :]
    )
    require(len(first) > 0, "No complete window. Reduce --history or --horizon")
    return first + history - 1


def _hdf_rows(table, indices):
    """Gather overlapping histories without large HDF5 point selections."""
    limit = max(1, _CHUNK // (table.shape[1] * table.dtype.itemsize))
    low, high = int(indices.min()), int(indices.max()) + 1
    if high - low <= limit:
        return table[low:high][indices - low]

    # Sparse histories repeat earlier samples and can run backwards at each
    # window boundary. Read sorted blocks, then restore order and repeats.
    used, inverse = np.unique(indices, return_inverse=True)
    stride = used[1] - used[0]
    if np.all(np.diff(used) == stride):
        return table[low : high : int(stride)][inverse]
    rows = np.empty((len(used), table.shape[1]), dtype=table.dtype)
    first = 0
    while first < len(used):
        start = int(used[first])
        end = int(used.searchsorted(start + limit))
        stop = int(used[end - 1]) + 1
        rows[first:end] = table[start:stop][used[first:end] - start]
        first = end
    return rows[inverse]


def _write(stage, data, centers, evaluation, info):
    # One member and a small batch at a time, including the two expanded tensors.
    with ZipFile(
        stage / "windows.npz", "x", compression=ZIP_DEFLATED, compresslevel=1
    ) as z:

        def emit(name, shape, dtype, batch):
            dtype = np.dtype(dtype)
            with z.open(name + ".npy", "w", force_zip64=True) as stream:
                npy.write_array_header_2_0(
                    stream,
                    dict(
                        descr=npy.dtype_to_descr(dtype),
                        fortran_order=False,
                        shape=shape,
                    ),
                )
                # Flatten the window and time axes. Even one long window can
                # span many chunks without allocating a full history tensor.
                width = prod(shape[2:])
                size = max(1, _CHUNK // (width * max(dtype.itemsize, 8)))
                length = prod(shape[:2])
                for lo in range(0, length, size):
                    block = batch(slice(lo, min(lo + size, length)))
                    stream.write(block.tobytes(order="C"))

        for key, x in (
            ("episode", data.episode[centers]),
            ("step", data.step[centers]),
            ("is_eval", evaluation),
        ):
            emit(key, x.shape, x.dtype, x.__getitem__)
        post = np.full(len(data.step), -1, dtype=np.int64)
        post[data.samples] = np.arange(len(data.samples))
        before = np.full_like(post, -1)
        before[1:] = np.where(data.edges, post[:-1], -1)
        frame_centers = before[centers] if info.get("image_history") else None
        for name, x, frame, count, start in (
            (
                "observation",
                data.observation,
                before,
                info["history"],
                1 - info["history"],
            ),
            ("action", data.action, post, info["horizon"], 0),
        ):
            shape = (len(centers), count)

            def rows(s):
                index = np.arange(s.start, s.stop, dtype=np.int64)
                if name == "observation" and frame_centers is not None:
                    samples = frame_centers[index // count] + (index % count) + start
                    return data.samples[samples] + 1
                return centers[index // count] + (index % count) + start

            def vectors(s):
                indices = rows(s)
                if isinstance(x, h5py.Dataset):
                    return _hdf_rows(x, indices)
                return x[indices]

            emit(name, (*shape, x.shape[1]), x.dtype, vectors)
            emit(name + "_row", shape, np.int64, rows)
            emit(name + "_frame", shape, np.int64, lambda s: frame[rows(s)])
    info.update(
        files=["windows.npz", "windows.json"], sha256=digest(stage / "windows.npz")
    )
    write_json(stage / "windows.json", info)


def windows(
    path,
    *,
    history=3,
    horizon=8,
    holdout=None,
    frames=None,
    image_history=False,
    out=None,
):
    """Preview counts or write full windows in source order. All rows train by default."""
    require(
        all(type(x) is int and x > 0 for x in (history, horizon)),
        "Use positive integers for history and horizon",
    )
    if holdout is not None:
        holdout = parse_holdout(holdout)
    require(type(image_history) is bool, "Use a boolean for image_history")
    sources = [Path(path)] + ([] if frames is None else [Path(frames)])
    if out is not None:
        out = Path(out)
        require(
            not out.exists() and not out.is_symlink(), "Choose a new output directory"
        )
        require(
            all(not out.resolve().is_relative_to(src.resolve()) for src in sources),
            "Choose an output directory outside the recording",
        )
    with ExitStack() as stack:
        try:
            data = _source(sources[0], stack)
            if frames is not None:
                _match(data, _source(sources[1], stack))
        except (
            KeyError,
            BadZipFile,
            EOFError,
            IndexError,
            TypeError,
            OverflowError,
        ) as e:
            raise ValueError(f"Invalid or incomplete window input: {e}") from e
        centers = _centers(data, history, horizon, image_history)
        ids, counts = np.unique(data.episode, return_counts=True)
        groups = np.searchsorted(ids, data.episode[centers])
        totals = np.bincount(groups, minlength=len(ids))
        sampled = np.bincount(
            np.searchsorted(ids, data.episode[data.samples]), minlength=len(ids)
        )
        episodes = [
            dict(id=int(k), rows=int(n), windows=int(w), frame_rows=int(m))
            for k, n, w, m in zip(ids, counts, totals, sampled)
        ]
        selected = evaluation_ids(holdout, ids[totals > 0])
        evaluation = (
            np.isin(data.episode[centers], selected)
            if selected
            else np.zeros(len(centers), bool)
        )
        n = len(centers)
        info = dict(
            schema="s2h.windows.v1",
            source=data.info,
            rows=len(data.step),
            windows=n,
            history=history,
            horizon=horizon,
            image_history=image_history,
            holdout=holdout,
            evaluation_episodes=selected,
            train=int((~evaluation).sum()),
            evaluation=int(evaluation.sum()),
            episodes=episodes,
            frame_rows=len(data.samples),
            observation_shape=[n, history, data.observation.shape[1]],
            action_shape=[n, horizon, data.action.shape[1]],
            observation_dtype=str(data.observation.dtype),
            action_dtype=str(data.action.dtype),
            phase="Observation through t before action t. Targets start at t.",
            row_index="Zero-based global control rows in the source.",
            frame_index="Global sample row, -1 if absent. observation_frame precedes the command. action_frame follows it.",
            files=[],
        )
        if out is not None:
            with new_folder(out) as stage:
                _write(stage, data, centers, evaluation, info)
        return info
