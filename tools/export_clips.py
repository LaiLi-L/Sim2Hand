"""Encode the exact measured views. No changes to the camera images or simulation clock."""

import argparse
import json
from pathlib import Path
import re
import base64
import tempfile
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "docs/media"


def export(folder, ffmpeg):
    from film_panda import checked

    checked(folder, MEDIA, copy=True)
    page = (ROOT / "docs/results/panda/showcase.html").read_text(encoding="utf8")
    data = json.loads(
        re.search(r'<script id="data"[^>]*>(.*?)</script>', page, re.S)[1]
    )
    frames = data["frames"]
    if (
        data["profile"] != "panda_handover_1"
        or not data["passed"]
        or len(frames) != 100
        or data["origins"]["live"]
    ):
        raise ValueError("Use the serial dual Panda showcase")
    for view, stream in (("Handover", 0), ("Wrist", 2)):
        with tempfile.TemporaryDirectory() as temp:
            for k, f in enumerate(frames):
                if f["id"] != k or abs(f["sim"] - (k + 1) / 5) > 0.0001:
                    raise ValueError("Unexpected sample")
                (Path(temp) / f"{k:03d}.jpg").write_bytes(
                    base64.b64decode(f["images"][stream], validate=True)
                )
            subprocess.run(
                [
                    ffmpeg,
                    "-nostdin",
                    "-v",
                    "error",
                    "-y",
                    "-framerate",
                    "5",
                    "-i",
                    str(Path(temp) / "%03d.jpg"),
                    "-vf",
                    "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "4",
                    "-crf",
                    "16",
                    "-movflags",
                    "+faststart",
                    "-an",
                    str(MEDIA / (view + ".mp4")),
                ],
                check=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    export(args.folder, args.ffmpeg)
