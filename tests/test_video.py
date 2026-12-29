"""Video discovery and alignment, including a reset inside one capture."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from sim2hand.extract import _clips, _encoder, _packaged_encoder, _views, extract
from sim2hand.storage import digest


def test_clips_keep_global_rows_and_do_not_cross_resets():
    segments = [dict(id=i, samples=n) for i, n in enumerate((2, 0, 5, 3))]
    assert _clips(segments) == [
        dict(segment=0, start=0, samples=2),
        dict(segment=2, start=2, samples=5),
        dict(segment=3, start=7, samples=3),
    ]


@pytest.mark.parametrize(
    "names", [[], "top", ["top", "top"], ["unknown"], ["../top"], [None]]
)
def test_no_empty_duplicate_or_unknown_exports(names):
    with pytest.raises(ValueError, match="camera"):
        _views(["top", "wrist"], names)


def test_export_filenames_unique_across_platforms():
    assert _views(["top", "wrist"], ["wrist", "top"]) == ["wrist", "top"]
    for names in (["CON"], ["A", "a"], ["../image"], ["a/b"], []):
        with pytest.raises(ValueError, match="[Cc]amera"):
            _views(names, None)


def test_ignore_implicit_working_directory_and_env_override(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    fake = tmp_path / name
    fake.write_bytes(b"")
    fake.chmod(0o700)
    monkeypatch.setenv("PATH", os.pathsep.join(["", ".", str(tmp_path)]))
    monkeypatch.setenv("IMAGEIO_FFMPEG_EXE", str(fake))
    monkeypatch.setattr(sys, "path", ["", ".", str(tmp_path)])
    with pytest.raises(ValueError, match="imageio-ffmpeg"):
        _encoder()


def test_optional_video_wheel_without_path(tmp_path, monkeypatch):
    installed = _packaged_encoder()
    if installed is None:
        pytest.skip("Install the platform wheel with the video extra")
    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("IMAGEIO_FFMPEG_EXE", str(tmp_path / "unused"))
    assert _encoder() == installed
    assert Path(installed).parent.name == "binaries"
    assert "libx264" in subprocess.check_output(
        [installed, "-hide_banner", "-encoders"], text=True, encoding="utf-8"
    )


@pytest.mark.skipif(
    os.getenv("S2H_TEST_GL") != "1", reason="Needs an offscreen context"
)
def test_mp4_encodes_each_episode_separately(tmp_path, monkeypatch):
    from sim2hand.adapters.gymnasium import record_env
    from sim2hand.mj import render
    from sim2hand.mj.registry import camera_specs

    pytest.importorskip("mujoco")
    gym = pytest.importorskip("gymnasium")
    pytest.importorskip("imageio")
    if _packaged_encoder():
        monkeypatch.setenv("PATH", "")
    try:
        ffmpeg = _encoder()
    except ValueError:
        pytest.skip("Install FFmpeg or the optional video extra")
    state, rgb, dest = tmp_path / "run", tmp_path / "rgb", tmp_path / "tables"
    with gym.make("Reacher-v5") as env:
        camera = camera_specs(env.unwrapped.model, 160)[0]
        camera["id"] = "top"
        with record_env(env, state, cameras=[camera]) as trial:
            for steps in (7, 11):
                trial.reset(seed=steps)
                for _ in range(steps):
                    trial.step(np.zeros(2))
        render(state, rgb, model=env.unwrapped.model, names=["top"])
        direct = tmp_path / "direct"
        checksum = digest(state / "trajectory.hdf5")
        extract(
            state,
            direct,
            images=True,
            video=True,
            model=env.unwrapped.model,
            cameras=["top"],
        )
        assert digest(state / "trajectory.hdf5") == checksum
        assert not list(direct.rglob("*.hdf5"))
        with pytest.raises(ValueError, match="already contains"):
            extract(rgb, tmp_path / "bad", images=True, model=env.unwrapped.model)
    result = extract(rgb, dest, images=True, video=True, cameras=["top"])
    info = json.loads((dest / result["metadata"]).read_bytes())
    raw = json.loads((direct / "columns.json").read_bytes())
    assert info["image_source"] == "render" and raw["image_source"] == "mujoco_state"
    assert [v["id"] for v in raw["views"]] == ["top"]
    for key in ("mp4", "cameras", "source_sha256", "samples", "controls"):
        assert raw[key] == info[key]
    from PIL import Image

    for jpg in (dest / "images/top").glob("*.jpg"):
        with Image.open(jpg) as a, Image.open(direct / "images/top" / jpg.name) as b:
            # The video path uses a higher JPEG quality. Compare pixels, not bytes.
            diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
            assert np.abs(diff).mean() < 4
    assert info["mp4"]["fps"] == 50
    assert info["mp4"]["clips"] == [
        dict(segment=0, start=0, samples=7),
        dict(segment=1, start=7, samples=11),
    ]
    assert len(list((dest / "images/top").glob("*.jpg"))) == 18
    for base, meta in ((dest, info), (direct, raw)):
        page = base / "index.html"
        assert digest(page) == meta["files"]["index.html"]
        html = page.read_text(encoding="utf-8")
        assert str(tmp_path) not in html and "data:video" not in html
        data = json.loads(html.split('id="data">')[1].split("</script>")[0])
        assert data["cameras"] == ["top"]
        assert [p["start"] for p in data["clips"]] == [0, 7]
        for i, n in enumerate((7, 11)):
            file = base / f"top.part-{i:06d}.mp4"
            assert data["clips"][i]["files"] == [file.name]
            assert meta["files"][file.name] == digest(file)
            assert len(_pixels(ffmpeg, file)) == n * 16 * 12 * 3


def _pixels(ffmpeg, file):
    return subprocess.check_output(
        [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(file),
            "-an",
            "-pix_fmt",
            "rgb24",
            "-vf",
            "scale=16:12",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
    )
