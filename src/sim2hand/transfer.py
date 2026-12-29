"""Copy only the data needed for reconstruction, without executable scripts or Kit logs."""

import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from .adapters.isaac.bundle import PROFILE, verified_files
from .episode import inspect_episode, metadata
from .inspect import require
from .render import check_file, live_registry, PANDA, VERSION
from .storage import digest, stream_digest
from .tasks import TASKS


def _inventory(src, meta):
    scene = meta["scene"]
    expected = {
        "manifest.json": digest(src / "manifest.json"),
        "trajectory.hdf5": meta["trajectory_sha256"],
    }
    if scene["profile"] == PROFILE:
        verified_files(src / "scene", scene["asset"])
        expected.update(
            {"scene/" + name: sha for name, sha in scene["asset"]["files"].items()}
        )
    live = live_registry(src, meta)
    if live:
        index = src / "live" / "index.json"
        expected["live/index.json"] = digest(index)
        require(
            json.loads(index.read_bytes()) == live, "Live index changed while packing"
        )
        for name, item in live["streams"].items():
            key = "live/" + name + ".hdf5"
            check_file(src / key, src, meta, item["spec"])
            expected[key] = item["sha256"]
    require(metadata(src, verify=False) == meta, "Recording changed while packing")
    return expected, list(live["streams"]) if live else []


def pack(source, out):
    """Make a relocatable capture for a compatible installation on another machine."""
    src, dest = Path(source).resolve(strict=True), Path(out).absolute()
    require(not dest.is_symlink(), "Select a new ordinary file or folder")
    dest = dest.resolve()
    require(
        not dest.exists() and not dest.is_relative_to(src),
        "Select a new destination outside the recording",
    )
    for name in ("manifest.json", "trajectory.hdf5"):
        require((src / name).resolve() == src / name, "Capture file escapes episode")
    require(not (src / "render.json").exists(), "Pack the original recording directory")
    # inspect_episode hashes the trajectory. Keep the original manifest so
    # _inventory can also reject a recording swapped during that inspection.
    meta = metadata(src, verify=False)
    report = inspect_episode(src, images=False)
    require(
        not report["missing_ticks"] and not report["missed"],
        "Incomplete command stream",
    )
    scene = meta["scene"]
    require(
        (scene["backend"] == "isaac" and scene["profile"] in (PROFILE, PANDA, VERSION))
        or (
            scene["backend"] == "mujoco"
            and scene["profile"] == "mujoco_qpos_v1"
            and scene.get("builtin") in TASKS
            and "integration" in scene
        ),
        "Pack a portable or built-in Isaac capture or a built-in MuJoCo task. Review custom models separately.",
    )
    files, streams = _inventory(src, meta)
    size = sum((src / key).stat().st_size for key in files)
    zipped = dest.suffix.lower() == ".zip"
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".s2h-pack-") as work:
        tmp = Path(work) / "payload"
        if zipped:
            # Write directly from the verified source. Only a single archive
            # occupies the destination volume, even for multi-gigabyte episodes.
            with ZipFile(tmp, "x", compression=ZIP_DEFLATED, compresslevel=1) as bundle:
                for key in sorted(files):
                    bundle.write(src / key, key)
            with ZipFile(tmp) as bundle:
                require(
                    sorted(bundle.namelist()) == sorted(files),
                    "Unexpected archive entries",
                )
                for key, sha in files.items():
                    with bundle.open(key) as stream:
                        require(
                            stream_digest(stream) == sha,
                            "Changed recording file: " + key,
                        )
        else:
            tmp.mkdir()
            for key, sha in files.items():
                file = tmp / key
                file.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(src / key, file)
                require(digest(file) == sha, "Changed recording file: " + key)
        archive_sha256 = digest(tmp) if zipped else None
        output_bytes = tmp.stat().st_size if zipped else size
        require(
            not dest.exists() and not dest.is_symlink(), "Destination already exists"
        )
        os.rename(tmp, dest)
    return dict(
        episode=meta["episode_id"],
        profile=scene["profile"],
        files=len(files),
        bytes=size,
        output_bytes=output_bytes,
        live=streams,
        samples=meta["samples"],
        output=str(dest),
        archive_sha256=archive_sha256,
    )
