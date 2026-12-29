"""Named command tables for native MuJoCo and the built-in Isaac Sim hosts."""

import csv
import math
from pathlib import Path

import numpy as np


def read_csv(path, names):
    """Yield ordered commands from an exact set of named columns."""
    if not names or len(set(names)) != len(names):
        raise ValueError("Use unique actuator names for CSV control")
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, strict=True)
        header = next(reader, [])
        if len(header) != len(names) or set(header) != set(names):
            raise ValueError(
                "Expected one CSV column per actuator: " + ", ".join(names)
            )
        order = [header.index(k) for k in names]
        seen = False
        for row in reader:
            if len(row) != len(order):
                raise ValueError(f"Wrong column count at CSV line {reader.line_num}")
            try:
                action = np.array([float(row[i]) for i in order])
                if not np.isfinite(action).all():
                    raise ValueError("Non-finite control")
            except ValueError as exc:
                raise ValueError(
                    f"Invalid number at CSV line {reader.line_num}"
                ) from exc
            seen = True
            yield action
        if not seen:
            raise ValueError("Supply at least one control row")


def write_csv(path, names, rows):
    with Path(path).open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(names)
        writer.writerows(rows)


def isaac_table(variant):
    from .adapters.isaac import desk, handover

    if variant in ("panda", "tower"):
        from .adapters.isaac.panda import PandaDesk

        arms = PandaDesk.robot_ids
        joints = handover.JOINTS
        units = handover.UNITS
        source, count = handover.scripted, handover.DEMO_STEPS
        if variant == "tower":
            from .hosts.tower import targets

            source = targets
    elif variant in ("desk", "bench"):
        arms = ("Left", "Right") if variant == "desk" else ("Port", "Starboard")
        joints = desk.NAMES
        units = ["m"] * 10
        source, count = desk.scripted, 420
    else:
        raise ValueError("Choose desk, bench, panda or tower")
    names = [f"{arm}/{joint}" for arm in arms for joint in joints]
    return names, units, source, count


def isaac_run(
    out, *, variant="desk", controls=None, width=320, record_hz=5, label=None, **runtime
):
    """Launch an isolated headless host using the existing Isaac budget checks."""
    from .adapters.isaac.desk import WIDTHS
    from .storage import digest
    from .workflow import capture_host

    if width not in WIDTHS or not math.isfinite(record_hz) or not 0 < record_hz <= 60:
        raise ValueError("Choose a supported width and a sample rate up to 60 Hz")
    names, _, trajectory, horizon = isaac_table(variant)
    if controls is None:
        from tempfile import TemporaryDirectory
        from .hosts.tower import check

        if variant != "tower":
            raise ValueError("Specify a control CSV with --controls")
        if record_hz < 2:
            raise ValueError("Use at least 2 Hz to check the settled stack")
        with TemporaryDirectory() as tmp:
            table = Path(tmp) / "tower.csv"
            write_csv(table, names, (trajectory(k) for k in range(horizon)))
            run = isaac_run(
                out,
                variant="panda",
                controls=table,
                width=width,
                record_hz=record_hz,
                label=label or "Stack two bars using a shared grasp",
                **runtime,
            )
        run["result"]["stack"] = check(Path(out))
        return run
    path = Path(controls).resolve(strict=True)
    count = sum(1 for _ in read_csv(path, names))
    if count * record_hz < 60:
        raise ValueError("Provide enough targets for at least one recorded sample")
    args = [
        str(path),
        digest(path),
        "panda" if variant == "tower" else variant,
        str(width),
        str(record_hz),
        label or "Follow joint position targets",
    ]
    return capture_host(
        Path(__file__).with_name("hosts") / "trajectory.py", out, args=args, **runtime
    )
