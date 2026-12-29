"""Lossless numeric tables and optional JPEGs, with no training-loader dependency."""

from contextlib import contextmanager, nullcontext
import csv
import os
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED

import h5py
import numpy as np

from .config import Config
from .episode import inspect_episode, metadata
from .inspect import require
from .render import version_path
from .scenes import new_folder
from .storage import digest, write_json

_FIELDS = {
    "commands": (
        "segment",
        "source",
        "control_id",
        "begin",
        "time",
        "begin_tick",
        "tick",
        "begin_physics",
        "physics_step",
        "loop",
        "input_seq",
        "pre_q",
        "action",
        "post_q",
        "events",
    ),
    "samples": (
        "segment",
        "source",
        "control_id",
        "sample_id",
        "time",
        "target_time",
        "tick",
        "physics_step",
        "missed",
        "q",
        "velocity",
        "objects",
        "mounts",
        "root",
        "other_roots",
        "events",
        "native_qpos",
    ),
}


def _csv(file, group, fields):
    count = len(group[fields[0]])
    with file.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                key + "".join(f"[{i}]" for i in index)
                for key in fields
                for index in np.ndindex(group[key].shape[1:])
            ]
        )
        for start in range(0, count, 512):
            length = min(512, count - start)
            columns = [
                group[k][start : start + length].reshape(length, -1) for k in fields
            ]
            for row in zip(*columns):
                # Never coerce exact int64 source identifiers through float64.
                writer.writerow(v for values in row for v in values)


def _npz(archive, name, ds):
    from numpy.lib.format import dtype_to_descr, write_array_header_2_0

    with archive.open(name + ".npy", "w", force_zip64=True) as stream:
        write_array_header_2_0(
            stream,
            dict(descr=dtype_to_descr(ds.dtype), fortran_order=False, shape=ds.shape),
        )
        for start in range(0, len(ds), 512):
            stream.write(ds[start : start + 512].tobytes(order="C"))


def _packaged_encoder():
    """Find the binary listed by the optional wheel without importing its code."""
    from importlib.metadata import distributions
    import sys

    roots = dict.fromkeys(
        Path(p).resolve()
        for p in sys.path
        if p and Path(p).is_absolute() and Path(p).resolve() != Path.cwd()
    )
    folder = Path("imageio_ffmpeg", "binaries")
    for dist in distributions(name="imageio-ffmpeg", path=list(map(str, roots))):
        root = Path(dist.locate_file("")).resolve()
        if root not in roots:
            continue
        for entry in dist.files or ():
            relative = Path(str(entry))
            if relative.parent != folder or not relative.name.startswith("ffmpeg-"):
                continue
            binary = root / relative
            if (
                (binary.suffix == ".exe") == (os.name == "nt")
                and binary.resolve() == binary
                and binary.is_file()
                and os.access(binary, os.X_OK)
            ):
                return str(binary)


def _encoder():
    # Only consider installed binaries on absolute PATH entries, never the
    # recording directory or a command supplied by an imported recipe.
    name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    for entry in os.get_exec_path():
        if entry and Path(entry).is_absolute() and Path(entry).resolve() != Path.cwd():
            binary = Path(entry) / name
            if binary.is_file() and os.access(binary, os.X_OK):
                return str(binary)
    bundled = _packaged_encoder()
    if bundled:
        return bundled
    raise ValueError(
        "Install FFmpeg with libx264 on PATH or run python -m pip install imageio-ffmpeg"
    )


def _clips(segments):
    """Map global sample rows to continuous intervals, omitting empty segments."""
    clips = []
    start = 0
    for segment in segments:
        count = segment["samples"]
        if count:
            clips.append(dict(segment=segment["id"], start=start, samples=count))
        start += count
    return clips


def _video(ffmpeg, frames, fps, path):
    """Pipe one verified JPEG per sample. No intermediate frame directory."""
    args = [
        ffmpeg,
        "-nostdin",
        "-nostats",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "mjpeg",
        "-framerate",
        str(fps),
        "-threads",
        "2",
        "-i",
        "pipe:0",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-colorspace",
        "bt709",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-threads",
        "2",
        "-movflags",
        "+faststart",
        "-an",
        str(path),
    ]
    message = "FFmpeg could not encode the video. Check libx264 and the output drive"
    with subprocess.Popen(args, stdin=subprocess.PIPE) as process:
        try:
            with process.stdin as pipe:
                for frame in frames:
                    pipe.write(frame.tobytes())
        except BrokenPipeError as exc:
            raise RuntimeError(message) from exc
        if process.wait() or not path.is_file() or not path.stat().st_size:
            raise RuntimeError(message)


def _views(available, cameras):
    """Resolve a subset before opening a renderer or an output file."""
    Config().resolve([dict(id=k) for k in available])
    require(available, "No camera streams are available")
    if cameras is None:
        cameras = available
    require(
        isinstance(cameras, (list, tuple))
        and cameras
        and all(isinstance(k, str) and k in available for k in cameras)
        and len({k.casefold() for k in cameras}) == len(cameras),
        "Select each camera once, with distinct filenames, from "
        + ", ".join(available),
    )
    return list(cameras)


@contextmanager
def _reader(name, rgb, native, samples):
    """Bind one camera. No graphics imports for an existing render."""
    if rgb is not None:
        yield rgb["streams/" + name + "/jpeg"].__getitem__
        return
    from .mj.registry import mount_ids
    from .mj.trace import jpeg
    from .mj.view import frame, renderer

    spec = next(v for v in native.scene["cameras"] if v["id"] == name)
    mount = mount_ids(native.model).get(spec["parent"])
    with renderer(native.model, spec["resolution"]) as gl:

        def read(i):
            native.restore(samples, i)
            pixels, _ = frame(gl, native.model, native.data, spec, mount=mount)
            return jpeg(pixels)

        yield read


def _clip_name(name, part, split):
    suffix = f".part-{part['segment']:06d}" if split else ""
    return f"{name}{suffix}.mp4"


def _viewer(stage, info, split):
    """Link sibling MP4s without duplicating a frame or carrying source paths."""
    from .report import write_page

    clips = info["mp4"]["clips"]
    names = info["cameras"]
    payload = dict(
        task=info["task"],
        cameras=names,
        samples=info["samples"],
        fps=info["record_hz"],
        clips=[dict(p, files=[_clip_name(n, p, split) for n in names]) for p in clips],
    )
    page = write_page("clips", payload, stage / "index.html")
    info["files"][page.name] = digest(page)


def _write_view(stage, info, name, read, images, encoder, clips, split):
    if images:
        folder = stage / "images" / name
        folder.mkdir(parents=True)

    def frames(start, count):
        for i in range(start, start + count):
            data = read(i)
            if images:
                (folder / f"{i:06d}.jpg").write_bytes(data.tobytes())
            yield data

    if encoder:
        for part in clips:
            file = stage / _clip_name(name, part, split)
            _video(
                encoder, frames(part["start"], part["samples"]), info["record_hz"], file
            )
            info["files"][file.name] = digest(file)
    else:
        for _ in frames(0, info["samples"]):
            pass


def extract(
    source,
    out,
    *,
    format="npz",
    images=False,
    video=False,
    model=None,
    cameras=None,
    ffmpeg=None,
):
    """Export tables plus optional clips or JPEGs, joining samples by source.

    A rendered episode reuses its original JPEGs. For replayable MuJoCo
    state, restore the requested views one at a time without an RGB dataset.
    """
    require(format in ("csv", "npz"), "Choose csv or npz")
    path = Path(source).resolve(strict=True)
    require(path.is_dir(), "Choose a Sim2Hand recording or render directory")
    require(
        not Path(out).resolve().is_relative_to(path),
        "Use an output outside the recording",
    )
    media = images or video
    require(ffmpeg is None or video, "A custom FFmpeg executable requires video=True")
    require(
        media or (model is None and cameras is None),
        "Use --camera or --model with --images or --video",
    )
    native = None
    if media and not (path / "render.json").is_file():
        from .mj.replay import Source
        from .mj.registry import check_views

        scene = metadata(path, verify=False)["scene"]
        require(
            scene["backend"] == "mujoco" and "integration" in scene,
            "Select a rendered episode or a replayable MuJoCo recording for JPEG or MP4 extraction",
        )
        native = Source(path, model)
        check_views(native.scene["cameras"], native.scene["mounts"])
        report = native.report
    else:
        require(model is None, "A rendered episode already contains its camera frames")
        report = inspect_episode(path, images=media)
    active = version_path(path) if "render_id" in report else None
    if active:
        require(
            active.name == report["render_id"],
            "Active render changed during inspection",
        )
    root = active / "episode" if active else path
    meta = native.meta if native else metadata(root, verify=False)
    if media:
        names = _views(report["cameras"], cameras)
    clips, encoder, split = [], None, False
    require(
        meta["episode_id"] == report["episode_id"],
        "Recording changed during inspection",
    )
    if video:
        require(
            not (report["missed"] or report["missing_ticks"]),
            "MP4 export needs continuous samples. Use --images for recordings with gaps",
        )
        clips = _clips(meta["segments"])
        require(clips, "MP4 export needs at least one recorded sample")
        split = len(meta["segments"]) > 1
        encoder = (
            _encoder() if ffmpeg is None else str(Path(ffmpeg).resolve(strict=True))
        )
    keys = (
        "backend",
        "profile",
        "task",
        "joints",
        "units",
        "action_names",
        "action_semantics",
        "phase",
        "episode_id",
    )
    info = {k: report[k] for k in keys}
    info.update(
        schema="s2h.tables.v1",
        format=format,
        controls=meta["controls"],
        samples=meta["samples"],
        source_sha256=meta["trajectory_sha256"],
        record_hz=report["nominal_fps"],
        control_hz=meta["scene"]["clock"]["hz"],
        segments=meta["segments"],
        objects=meta["scene"].get("objects", []),
        mounts=meta["scene"].get("mounts", []),
        join="samples.source indexes commands. Each sample follows that command.",
        missed=report["missed"],
        missing_ticks=report["missing_ticks"],
        columns={},
        cameras=[],
        files={},
    )
    with new_folder(out) as stage, h5py.File(root / "trajectory.hdf5", "r") as f:
        archive = (
            ZipFile(
                stage / "trajectory.npz", "x", compression=ZIP_DEFLATED, compresslevel=1
            )
            if format == "npz"
            else nullcontext()
        )
        with archive as arrays:
            for name, keys in _FIELDS.items():
                group = f[name]
                fields = [k for k in keys if k in group]
                for k in fields:
                    ds = group[k]
                    require(ds.dtype.kind in "bifu", "Expected a numeric column")
                    info["columns"][name + "_" + k] = dict(
                        shape=list(ds.shape), dtype=str(ds.dtype)
                    )
                    if arrays is not None:
                        _npz(arrays, name + "_" + k, ds)
                if format == "csv":
                    _csv(stage / (name + ".csv"), group, fields)
        for file in stage.iterdir():
            info["files"][file.name] = digest(file)
        if media:
            with (
                h5py.File(active / "images.hdf5", "r") if active else nullcontext()
            ) as rgb:
                for name in names:
                    with _reader(name, rgb, native, f["samples"]) as read:
                        _write_view(
                            stage, info, name, read, images, encoder, clips, split
                        )
            info.update(
                cameras=names, image_source="render" if active else "mujoco_state"
            )
            if active:
                info["render_id"] = report["render_id"]
            else:
                views = {v["id"]: v for v in native.scene["cameras"]}
                info["views"] = [views[name] for name in names]
                info["model_sha256"] = native.scene["integration"]["model_sha256"]
            if images:
                info["jpeg"] = "images/<camera>/<sample_id:06d>.jpg"
            if video:
                info["mp4"] = dict(
                    path="<camera>.part-<segment:06d>.mp4" if split else "<camera>.mp4",
                    fps=info["record_hz"],
                    clips=clips,
                )
                _viewer(stage, info, split)
        write_json(stage / "columns.json", info)
    return dict(
        format=format,
        controls=info["controls"],
        samples=info["samples"],
        cameras=info["cameras"],
        files=list(info["files"]),
        metadata="columns.json",
    )
