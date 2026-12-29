"""Read camera-aligned training windows from their original merged render."""

from contextlib import ExitStack
import json
from math import prod
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np

from .episode import metadata
from .inspect import dataset, decode, require
from .render import _verify_version, select_views, version_path
from .storage import digest
from .windows import _header, evaluation_ids, parse_holdout


def _rows(path, info):
    """Keep a small deflate stream open for each column, never a whole tensor."""
    count, history, horizon = (info[k] for k in ("windows", "history", "horizon"))
    require(
        all(type(x) is int and x > 0 for x in (count, history, horizon)),
        "Invalid window dimensions",
    )
    shapes = {
        "is_eval": (),
        "episode": (),
        "step": (),
        "observation": tuple(info["observation_shape"][1:]),
        "action": tuple(info["action_shape"][1:]),
        "observation_frame": (history,),
        "observation_row": (history,),
        "action_frame": (horizon,),
        "action_row": (horizon,),
    }
    require(
        all(
            len(shapes[k]) == 2 and shapes[k][0] == n and shapes[k][1] > 0
            for k, n in (("observation", history), ("action", horizon))
        ),
        "Invalid window shape",
    )
    with ZipFile(path) as z, ExitStack() as stack:
        names = {k + ".npy" for k in shapes}
        require(
            set(z.namelist()) == names and len(z.namelist()) == len(names),
            "Invalid or duplicate window columns",
        )
        columns = {}
        for name, tail in shapes.items():
            member = z.getinfo(name + ".npy")
            stream = stack.enter_context(z.open(member))
            shape, fortran, dtype, _ = _header(stream, member)
            kinds = (
                "iuf"
                if name in ("action", "observation")
                else "b"
                if name == "is_eval"
                else "i"
            )
            row_bytes = prod(tail) * dtype.itemsize
            require(
                not fortran
                and shape == (count, *tail)
                and dtype.kind in kinds
                and row_bytes <= 64 * 1024**2,
                "Invalid row layout in " + name,
            )
            columns[name] = stream, dtype, row_bytes
        for _ in range(count):
            row = {}
            for name, (stream, dtype, size) in columns.items():
                raw = stream.read(size)
                require(len(raw) == size, "Incomplete " + name + " window")
                value = np.frombuffer(raw, dtype=dtype)
                row[name] = (
                    value.reshape(shapes[name]).copy()
                    if shapes[name]
                    else value[0].item()
                )
            yield row


def iter_rgb_windows(folder, rendered, *, names=None, split="train"):
    """Yield one sample at a time, with uint8 THWC arrays keyed by camera name.

    Create the numeric windows with --image-history, using a recording or
    its merged render as the frame source. No simulator is required at read time.
    """
    require(split in ("train", "eval", "all"), "Choose train, eval or all")
    folder = Path(folder)
    table = folder / "windows.npz"
    info = json.loads((folder / "windows.json").read_bytes())
    require(
        info.get("schema") == "s2h.windows.v1" and info.get("image_history") is True,
        "Generate these windows with --image-history",
    )
    require(digest(table) == info["sha256"], "Window data changed")
    rule = info["holdout"]
    selected = evaluation_ids(
        parse_holdout(rule) if rule is not None else None,
        (e["id"] for e in info["episodes"] if e["windows"]),
    )
    require(info.get("evaluation_episodes", selected) == selected, "Split mismatch")
    held_out = set(selected)
    version = version_path(rendered)
    report = _verify_version(version, images=False)
    require(report["render_id"] == version.name, "Render directory ID mismatch")
    src = info["source"]
    recorded = src.get("frames", src)
    meta = metadata(version / "episode", verify=False)
    require(
        recorded.get("kind") == "recording"
        and recorded["episode_id"] == meta["episode_id"]
        and recorded["sha256"] == meta["trajectory_sha256"]
        and info["frame_rows"] == meta["samples"],
        "Use the render of the same recording. Pair transitions with --frames pointing to that recording",
    )
    recipe = json.loads((version / "index.json").read_bytes())["recipe"]
    views = select_views(recipe["cameras"], names)
    sizes = {v["id"]: tuple(v["resolution"]) for v in views}
    with (
        h5py.File(version / "images.hdf5", "r") as f,
        h5py.File(version / "episode" / "trajectory.hdf5", "r") as log,
    ):
        streams = {
            name: dataset(f, "observations/images/" + name, (meta["samples"],))
            for name in sizes
        }
        controls = dataset(log, "samples/source")
        episodes = dataset(log, "samples/segment")
        cache = {}
        for row in _rows(table, info):
            require(row["is_eval"] == (row["episode"] in held_out), "Split mismatch")
            if split != "all" and row["is_eval"] != (split == "eval"):
                continue
            frames = row["observation_frame"]
            first, last = int(frames[0]), int(frames[-1])
            require(
                0 <= first <= last < meta["samples"]
                and (np.diff(frames) == 1).all()
                and (episodes[first : last + 1] == row["episode"]).all()
                and np.array_equal(
                    controls[first : last + 1] + 1, row["observation_row"]
                )
                and row["observation_row"][-1] == row["action_row"][0],
                "Mismatched image and control window",
            )
            # Consecutive windows share most frames. Only decode the new ones.
            cache = {i: frame for i, frame in cache.items() if first <= i <= last}
            for i in range(first, last + 1):
                if i not in cache:
                    cache[i] = {
                        name: decode(ds[i], sizes[name]) for name, ds in streams.items()
                    }
            row["rgb"] = {
                name: np.stack([cache[i][name] for i in frames]) for name in sizes
            }
            yield row
