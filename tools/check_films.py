"""Decode the gallery and compare every video timestamp against the published samples."""

from fractions import Fraction
from hashlib import sha256
import json
import math
from itertools import accumulate
from pathlib import Path
import subprocess

MEDIA = Path(__file__).resolve().parents[1] / "docs/media"
TASKS = MEDIA / "tasks"


def recordings():
    for group in ("native", "gym", "robotics", "control"):
        for task, result in json.loads((TASKS / f"{group}.json").read_bytes()).items():
            films = [TASKS / f"{task}-{camera}.mp4" for camera in result["cameras"]]
            episodes = result.get("episodes", [])
            counts = [e["controls"] for e in episodes]
            if len(counts) > 1 and sum(counts) != result["samples"]:
                raise ValueError(f"Check per-episode sample counts for {task}")
            yield (
                task,
                result["record_hz"],
                result["samples"],
                films,
                list(accumulate(counts[:-1])),
            )
    for result in json.loads((MEDIA / "tasks.json").read_bytes()):
        name = result["task"]
        for file in (MEDIA / f"{name}.mp4", TASKS / f"{name}-wrist.mp4"):
            if sha256(file.read_bytes()).hexdigest() != result["files"][file.name]:
                raise ValueError(f"Unmatched recording for {file.name}")
        yield (
            name,
            result["hz"],
            result["controls"],
            [MEDIA / f"{name}.mp4", TASKS / f"{name}-wrist.mp4"],
            [],
        )
    yield "Handover", 5, 100, [MEDIA / "Handover.mp4", MEDIA / "Wrist.mp4"], []
    yield (
        "desk",
        5,
        35,
        [TASKS / f"desk-{v}.mp4" for v in ("high", "left", "right")],
        [],
    )
    yield "tower", 15, 300, [TASKS / "tower-front.mp4", TASKS / "tower-detail.mp4"], []


def frames(path, hz, n):
    decoded = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name,width,height,avg_frame_rate:frame=pts_time",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        check=True,
    )
    if decoded.stderr:
        raise ValueError(f"{path.name}: {decoded.stderr.decode(errors='replace')}")
    clip = json.loads(decoded.stdout)
    (stream,) = clip["streams"]
    if (
        stream["codec_name"] != "h264"
        or Fraction(stream["avg_frame_rate"]) != hz
        or stream["width"] < 640
        or stream["width"] * 3 != stream["height"] * 4
    ):
        raise ValueError(f"Wrong format or frame rate in {path.name}")
    if len(clip["frames"]) != n or any(
        abs(float(row["pts_time"]) - i / hz) > 1e-6
        for i, row in enumerate(clip["frames"])
    ):
        raise ValueError(f"Missing or shifted samples in {path.name}")


def check_path(task, data, n, hz, edges):
    """Recompute every distance and speed, never connecting consecutive episodes."""
    parts = data["segments"]
    if [s["rows"][0][0] for s in parts] != [0, *edges]:
        raise ValueError(f"Check reset boundaries for {task}")
    count = 0
    for segment, part in enumerate(parts):
        distance = 0.0
        prior = None
        for row in part["rows"]:
            if row[:2] != [count, segment] or not all(map(math.isfinite, row[:8])):
                raise ValueError(f"Check sample {count} of {task}")
            if prior is not None:
                dt = row[3] - prior[3]
                step = math.dist(row[4:7], prior[4:7])
                distance += step
                if abs(dt - 1 / hz) > 1e-6 or not math.isclose(
                    row[8], step / dt, abs_tol=1e-10
                ):
                    raise ValueError(f"Check speed or timing at {task} sample {count}")
            elif row[8] is not None:
                raise ValueError(f"Expected an empty initial speed in {task}")
            if not math.isclose(row[7], distance, abs_tol=1e-10):
                raise ValueError(f"Check path length at {task} sample {count}")
            count += 1
            prior = row
        if len(part["rows"]) != part["samples"] or not math.isclose(
            distance, part["distance_m"], abs_tol=1e-10
        ):
            raise ValueError(f"Check episode {segment} of {task}")
    if count != n or data["total_segments"] != len(parts):
        raise ValueError(f"Missing 3D path samples in {task}")


def check_contacts(task, data, reference):
    segments = data["segments"]
    if len(segments) != len(reference["segments"]):
        raise ValueError(f"Check contact resets for {task}")
    for part, path in zip(segments, reference["segments"]):
        bins, lanes = part["bins"], part["lanes"]
        if (
            part["id"] != path["id"]
            or part["width"] != 1
            or len(bins) != part["ticks"]
            or len(lanes) != part["channels"]
            or len(part["frames"]) != len(path["rows"])
        ):
            raise ValueError(f"Incomplete timeline for {task}")
        for (i, k), row in zip(part["frames"], path["rows"]):
            t, end, source, stop, _ = bins[k]
            if i != row[0] or not (source == stop == row[2] and t == end == row[3]):
                raise ValueError(f"Contact and film disagree at {task} frame {i}")
        windows = 0
        for lane in lanes:
            values = lane["values"]
            if len(values) != len(bins) or not all(
                math.isfinite(v) and v >= 0 for v in values
            ):
                raise ValueError(f"Invalid contact series for {task}")
            if data["method"] != "sample" and not set(values) <= {0, 1}:
                raise ValueError(f"Expected binary contact flags for {task}")
            windows += sum(
                bool(v) and (i == 0 or not values[i - 1]) for i, v in enumerate(values)
            )
        if part["windows"] != windows:
            raise ValueError(f"Contact window count mismatch for {task}")


def main():
    from film_previews import previews

    for name, body in previews(TASKS).items():
        if (TASKS / name).read_text(encoding="utf-8") != body:
            raise ValueError(f"Refresh {name} with tools/film_previews.py")

    source = (TASKS / "series.js").read_text(encoding="utf-8")
    charts = json.loads(
        source.removeprefix("const S2H_SERIES = ").strip().removesuffix(";")
    )
    seen = set()
    html = (TASKS / "paths.html").read_text(encoding="utf-8")
    tracks = json.loads(html.split('id="data">', 1)[1].split("</script>", 1)[0])[
        "paths"
    ]
    html = (TASKS / "contacts.html").read_text(encoding="utf-8")
    timelines = json.loads(html.split('id="data">', 1)[1].split("</script>", 1)[0])[
        "contacts"
    ]
    contact_count = len(timelines)
    count = 0
    signals = 0
    for task, hz, n, paths, breaks in recordings():
        track = tracks.pop(task)
        check_path(task, track, n, hz, breaks)
        signal = charts.pop(task)
        if bool(signal.get("contacts")) != (task in timelines):
            raise ValueError(f"Missing contact timeline or button for {task}")
        if task in timelines:
            check_contacts(task, timelines.pop(task), track)
        if (
            signal["hz"] != hz
            or len(signal["values"]) != n
            or not all(map(math.isfinite, signal["values"]))
            or signal["breaks"] != breaks
        ):
            raise ValueError(f"Check time series and segments for {task}")
        signals += n
        for path in paths:
            if path in seen:
                raise ValueError(f"Repeated view: {path.name}")
            frames(path, hz, n)
            seen.add(path)
            count += n
        print(task, len(paths), "views,", n, "samples at", hz, "Hz")
    if charts or tracks or timelines or seen != set(MEDIA.rglob("*.mp4")):
        raise ValueError("Check for charts or videos without a task")
    print(
        f"{len(seen)} videos, {count} frames, {signals} measurements with 3D paths and {contact_count} contact timelines verified"
    )


if __name__ == "__main__":
    main()
