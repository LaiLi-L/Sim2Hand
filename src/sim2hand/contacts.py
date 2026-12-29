"""Inspect recorded Isaac contact flags or reconstruct MuJoCo contact loads."""

import csv
import json
import math
from pathlib import Path

import h5py
import numpy as np

from .episode import inspect_episode, metadata
from .inspect import dataset, require
from .motion import _episode
from .pages import page_template
from .scenes import new_folder
from .storage import write_json

MAX_BINS = 8192
MAX_PARTS = 256
MAX_LANES = 64


def method(scene):
    """Describe what this recording can measure, without opening a simulator."""
    if scene.get("backend") == "mujoco" and "integration" in scene:
        return "sample"
    if scene.get("backend") == "isaac":
        from .adapters.isaac.desk import VERSION
        from .adapters.isaac.handover import PROFILE, EVENT_NAMES

        names = scene.get("event_names")
        if scene["profile"] == PROFILE and names == EVENT_NAMES:
            return "substep"
        if scene["profile"] == VERSION and names == [
            "pad A contact",
            "pad B contact",
            "table contact",
        ]:
            return "interval"


def _sensors(mode):
    if mode == "interval":
        return [("Target", name) for name in ("pad A", "pad B", "table")]
    from .adapters.isaac.handover import CONTACTS, PARTS

    return [(part, finger) for part in PARTS for finger in CONTACTS]


def _isaac(root, meta, steps, labels, segment):
    with h5py.File(root / "trajectory.hdf5") as f:
        c = f["commands"]
        flags = dataset(f, "commands/events", (meta["controls"], len(labels) * steps))
        for lo in range(0, meta["controls"], 1024):
            block = slice(lo, lo + 1024)
            bits = flags[block]
            require(np.isin(bits, [0, 1]).all(), "Expected binary contact flags")
            times = c["time"][block]
            start = c["begin"][block]
            require(
                np.all(c["physics_step"][block] - c["begin_physics"][block] == 2)
                and np.allclose(times - start, 1 / 60, atol=1e-6, rtol=0),
                "Expected two equal 120 Hz steps per command",
            )
            for j, part in enumerate(c["segment"][block]):
                if segment is not None and part != segment:
                    continue
                for step, row in enumerate(bits[j].reshape(steps, -1), 1):
                    # The desk stores the OR of both 120 Hz steps. Keep it at
                    # the end of its command. The Panda logs both separately.
                    t = times[j] if step == steps else (start[j] + times[j]) / 2
                    hits = {
                        i: (None, None, None) for i, active in enumerate(row) if active
                    }
                    yield (
                        int(part),
                        lo + j,
                        step if steps == 2 else None,
                        float(t),
                        hits,
                    )


def _loads(src, labels, segment, minimum):
    from .mj.models import engine
    from .mj.registry import body_names

    mj, m, d = engine(), src.model, src.data
    bodies = body_names(m)
    ids = {}
    force = np.empty(6, dtype=np.float64)

    def entity(contact, side):
        geom = int(contact.geom[side])
        if geom >= 0:
            return int(m.geom_bodyid[geom])
        flex = int(contact.flex[side])
        require(0 <= flex < m.nflex, "Unknown contact participant")
        return len(bodies) + flex

    def name(index):
        if index < len(bodies):
            return bodies[index]
        flex = index - len(bodies)
        return f"flex[{flex}] {m.flex(flex).name}".rstrip()

    with h5py.File(src.file) as f:
        group = f["samples"]
        for i in range(src.meta["samples"]):
            part = int(group["segment"][i])
            if segment is not None and part != segment:
                continue
            src.restore(group, i)
            pairs = {}
            for k in range(d.ncon):
                contact = d.contact[k]
                if contact.efc_address < 0:
                    continue
                mj.mj_contactForce(m, d, k, force)
                normal, gap = float(force[0]), float(contact.dist)
                require(
                    math.isfinite(normal) and math.isfinite(gap), "Non-finite contact"
                )
                if normal <= 0:
                    continue
                key = tuple(sorted((entity(contact, 0), entity(contact, 1))))
                count, load, dist = pairs.get(key, (0, 0.0, gap))
                pairs[key] = (count + 1, load + normal, min(gap, dist))
            hits = {}
            for pair, value in pairs.items():
                if value[1] > minimum:
                    if pair not in ids:
                        ids[pair] = len(labels)
                        labels.append(tuple(map(name, pair)))
                    hits[ids[pair]] = value
            yield part, int(group["source"][i]), None, float(d.time), hits


def _cell(name):
    # Spreadsheet programs can interpret external model names as formulas.
    if name.lstrip().startswith(
        ("=", "+", "-", "@", "＝", "＋", "－", "＠")
    ) or name.startswith(("\t", "\n", "\r")):
        return "'" + name
    return name


def _export(folder, rows, parts, labels, mode):
    """Stream every observed tick and window. Bound only the HTML preview."""
    stats, preview = [], []
    budget = MAX_BINS
    with (
        (folder / "ticks.csv").open("x", encoding="utf-8", newline="") as a,
        (folder / "contacts.csv").open("x", encoding="utf-8", newline="") as b,
        (folder / "windows.csv").open("x", encoding="utf-8", newline="") as c,
    ):
        ticks, hits, windows = map(csv.writer, (a, b, c))
        timing = ["segment", "tick", "source", "substep", "time_s"]
        ticks.writerow([*timing, "active_pairs"])
        pair = ["channel", "participant_a", "participant_b"]
        hits.writerow([*timing, *pair, "points", "normal_n", "min_distance_m"])
        names = {}

        def channel(key):
            if key not in names:
                names[key] = (key, *map(_cell, labels[key]))
            return names[key]

        windows.writerow(
            [
                "segment",
                *pair,
                "first_source",
                "last_source",
                "first_tick",
                "last_tick",
                "first_time_s",
                "last_time_s",
                "ticks",
                "peak_normal_n",
                "peak_tick",
            ]
        )
        for j, (part, count) in enumerate(parts):
            width = 1
            draw = j < MAX_PARTS
            if draw:
                n = min(count, budget // (min(len(parts), MAX_PARTS) - j))
                width = (count + n - 1) // n
                size = (count + width - 1) // width
                budget -= size
                bins, lanes = [], {}
            summary = dict(id=part, ticks=count, active_ticks=0, windows=0)
            active = {}
            seen = set(range(len(labels))) if mode != "sample" else set()

            def close(key, stop):
                start, first, command, peak, at = active.pop(key)
                windows.writerow(
                    [
                        part,
                        *channel(key),
                        command,
                        previous,
                        start,
                        stop - 1,
                        first,
                        last,
                        stop - start,
                        peak,
                        at,
                    ]
                )
                summary["windows"] += 1

            previous, last = None, -math.inf
            for i in range(count):
                sid, source, step, t, values = next(rows)
                require(sid == part and t > last, "Unexpected contact clock")
                event = (part, i, source, step, t)
                ticks.writerow((*event, len(values)))
                summary["active_ticks"] += bool(values)
                if draw:
                    if i % width == 0:
                        bins.append([t, t, source, source, step])
                    else:
                        bins[-1][1] = t
                        bins[-1][3] = source
                        bins[-1][4] = None
                for key in sorted(active.keys() - values.keys()):
                    close(key, i)
                for key, (points, load, distance) in values.items():
                    hits.writerow((*event, *channel(key), points, load, distance))
                    if key not in active:
                        active[key] = [
                            i,
                            t,
                            source,
                            load,
                            i if load is not None else None,
                        ]
                    elif load is not None and load > active[key][3]:
                        active[key][3:] = load, i
                    seen.add(key)
                    if draw and (key in lanes or len(lanes) < MAX_LANES):
                        if key not in lanes:
                            lanes[key] = [0] * size
                        lanes[key][i // width] = max(lanes[key][i // width], load or 1)
                last, previous = t, source
            for key in list(active):
                close(key, count)
            summary["channels"] = len(seen)
            stats.append(summary)
            if draw:
                if mode != "sample":
                    for key in seen:
                        if key not in lanes:
                            lanes[key] = [0] * size
                traces = [dict(pair=labels[k], values=lanes[k]) for k in sorted(lanes)]
                preview.append(dict(**summary, bins=bins, width=width, lanes=traces))
    require(next(rows, None) is None, "Unexpected contact row count")
    return stats, preview


def contacts(source, out, *, model=None, segment=None, min_force=None):
    """Export contact events, inclusive windows and a local interactive timeline.

    min_force is a strict lower bound in newtons on the summed compressive
    normal loads for a MuJoCo body pair at one recorded sample.
    """
    return save_contacts(
        source, out, model=model, segment=segment, min_force=min_force
    )[0]


def save_contacts(source, out, *, model=None, segment=None, min_force=None):
    root = _episode(source)
    require(
        not Path(out).resolve().is_relative_to(Path(source).resolve()),
        "Write the timeline outside the recording",
    )
    require(segment is None or type(segment) is int and segment >= 0, "Invalid segment")
    meta = metadata(root, verify=False)
    mode = method(meta["scene"])
    require(
        mode,
        "Choose replayable MuJoCo state or a Panda or desk recording from Isaac Sim",
    )
    steps = 2 if mode == "substep" else 1
    if mode == "sample":
        from .mj.replay import Source

        if min_force is None:
            min_force = 0.0
        require(
            type(min_force) in (int, float)
            and math.isfinite(min_force)
            and min_force >= 0,
            "Choose a nonnegative force threshold in newtons",
        )
        src = Source(root, model)
        meta = src.meta
        labels = []
        rows = _loads(src, labels, segment, min_force)
        field = "samples"
    else:
        require(
            model is None and min_force is None, "Isaac Sim uses recorded contact flags"
        )
        report = inspect_episode(root, images=False)
        require(
            not report["missed"] and not report["missing_ticks"],
            "Incomplete control stream",
        )
        min_force = 0.01
        labels = _sensors(mode)
        rows = _isaac(root, meta, steps, labels, segment)
        field = "controls"
    parts = [
        (p["id"], p[field] * steps)
        for p in meta["segments"]
        if p[field] and (segment is None or segment == p["id"])
    ]
    require(parts, "Choose a segment with data")
    with new_folder(out) as stage:
        stats, preview = _export(stage, rows, parts, labels, mode)
        info = dict(
            backend=meta["scene"]["backend"],
            method=mode,
            threshold_n=min_force,
            total_segments=len(stats),
        )
        result = dict(
            **info,
            source_sha256=meta["trajectory_sha256"],
            channels=labels,
            segments=stats,
            report="index.html",
            ticks=sum(s["ticks"] for s in stats),
            windows=sum(s["windows"] for s in stats),
        )
        write_json(stage / "contacts.json", result)
        page = contact_page(dict(**info, segments=preview))
        (stage / "index.html").write_bytes(page.encode())
    return result, page


def contact_page(data):
    encoded = json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    return page_template("contacts").replace("__CONTACTS__", encoded)
