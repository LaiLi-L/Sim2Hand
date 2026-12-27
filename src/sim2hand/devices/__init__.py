"""Input intent in the host loop. No GUI hooks, device enumeration or HID I/O on import."""

from __future__ import annotations
from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path
import time

import numpy as np


def _vec(v):
    x = np.array(v, dtype=float, copy=True)
    if x.shape != (3,) or not np.isfinite(x).all():
        raise ValueError("Expected a finite 3-vector")
    return x


def _unit(x):
    norm = np.linalg.norm(x)
    if norm < 1e-6:
        raise ValueError("Unusable camera or tool axis")
    return x / norm


def observer_to_world(xyz, forward, up):
    """W moves into the view, A to screen left, Q toward world +Z."""
    f, u = _vec(forward), _vec(up)
    left = np.cross(u, f)
    left[2] = 0
    left = _unit(left)
    f[2] = 0
    if np.linalg.norm(f) < 0.15:
        f = u
        f[2] = 0
    front = _unit(f - left * np.dot(f, left))
    return np.column_stack((front, left, [0.0, 0.0, 1.0])) @ _vec(xyz)


@dataclass(frozen=True)
class MotionIntent:
    device: str
    seq: int
    monotonic_ns: int
    arm: str
    translation: tuple
    rotation: tuple
    closed: bool
    edges: tuple = ()
    frame: str = "world"
    units: str = "normalized"
    connected: bool = True

    def __post_init__(self):
        if (
            self.arm not in ("left", "right")
            or not isinstance(self.device, str)
            or not self.device
            or self.frame != "world"
            or self.units != "normalized"
            or type(self.seq) is not int
            or self.seq < 0
            or type(self.monotonic_ns) is not int
            or self.monotonic_ns < 0
            or type(self.connected) is not bool
            or type(self.closed) is not bool
        ):
            raise ValueError("Invalid input identity, coordinates or clock")
        for field in ("translation", "rotation"):
            x = _vec(getattr(self, field))
            if np.max(np.abs(x)) > 1.000001 or (not self.connected and np.any(x)):
                raise ValueError("Out-of-bounds motion or motion on disconnect")
            object.__setattr__(self, field, tuple(map(float, x)))
        if not isinstance(self.edges, (tuple, list)) or not all(
            isinstance(s, str) for s in self.edges
        ):
            raise ValueError("Expected discrete edge names")
        object.__setattr__(self, "edges", tuple(self.edges))


def replay(path):
    prev = {}
    with Path(path).open(encoding="utf-8-sig") as source:
        for row, line in enumerate(source, 1):
            try:
                item = MotionIntent(**json.loads(line))
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid intent at line {row}: {exc}") from exc
            last = prev.get(item.device)
            if last and (item.seq <= last.seq or item.monotonic_ns < last.monotonic_ns):
                raise ValueError(f"Reordered intent at line {row}")
            prev[item.device] = item
            yield item


def record(path, intents):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as dest:
        for item in intents:
            print(
                json.dumps(asdict(item), allow_nan=False, separators=(",", ":")),
                file=dest,
            )


class Source:
    def __init__(self, device, frame):
        if frame not in ("observer", "world"):
            raise ValueError("Select observer or world")
        self.device, self.frame = device, frame
        self.arm = "left"
        self.grip = dict(left=False, right=False)
        self.edges = []
        self.seq = -1
        self.last_ns = -1
        self.gated = False
        self.mode = None

    def select(self, arm):
        if arm not in self.grip:
            raise ValueError("Invalid arm")
        if self.arm != arm:
            self.arm = arm
            self.edges.append("select_" + arm)
            self.gated = True

    def _emit(self, xyz, rot, now, forward, up, connected=True):
        now = time.perf_counter_ns() if now is None else now
        if now < self.last_ns:
            raise ValueError("Input timestamp regressed")
        self.last_ns = now
        self.seq += 1
        xyz, rot = _vec(xyz), _vec(rot)
        mode = "translation" if np.any(xyz) else "rotation" if np.any(rot) else None
        if not connected:
            self.gated = True
        elif not mode:
            self.mode = None
            self.gated = False
        elif self.mode and self.mode != mode:
            self.gated = True
        if self.gated:
            xyz[:] = rot[:] = 0.0
        else:
            self.mode = mode
            if mode == "translation":
                rot[:] = 0.0
                if self.frame == "observer":
                    xyz = observer_to_world(xyz, forward, up)
        edges, self.edges = tuple(self.edges), []
        return MotionIntent(
            self.device,
            self.seq,
            now,
            self.arm,
            tuple(xyz.clip(-1, 1)),
            tuple(rot.clip(-1, 1)),
            self.grip[self.arm],
            edges,
            connected=connected,
        )


class Keyboard(Source):
    """Supply press/release events on the host thread. Held keys never repeat commands."""

    pairs = (("w", "s"), ("a", "d"), ("q", "e"), ("p", "l"), ("i", "j"), ("o", "k"))
    aliases = {
        "up": "w",
        "down": "s",
        "left": "a",
        "right": "d",
        "return": "enter",
        "escape": "esc",
    }
    commands = {
        ";": "home",
        "r": "random_reset",
        "esc": "exit",
        "v": "stage_i_view",
        "b": "birdview",
        "n": "robot1_camera",
        "m": "robot0_camera",
    }

    def __init__(self, profile="panda", frame="observer", device="keyboard"):
        super().__init__(device, frame)
        if profile not in ("cobot", "panda"):
            raise ValueError("Choose cobot or panda key bindings")
        self.profile = profile
        self.held = set()
        self.recording = "idle"

    def key(self, key, down=True):
        key = key.lower()
        if not down:
            self.held.discard(key)
            return
        if key in self.held:
            return
        self.held.add(key)
        if key in (",", ".", "tab"):
            self.select(
                {
                    ",": "left",
                    ".": "right",
                    "tab": "right" if self.arm == "left" else "left",
                }[key]
            )
        elif key in ("g", "h"):
            self.grip[self.arm] = key == "h"
            self.edges.append("close" if key == "h" else "open")
        elif key == "space":
            if self.recording == "idle":
                self.recording, edge = "recording", "start"
            elif self.profile == "cobot":
                self.recording, edge = "idle", "save"
            elif self.recording == "paused":
                self.recording, edge = "recording", "resume"
            else:
                self.recording, edge = "paused", "pause"
            self.edges.append(edge)
        elif key == "enter" and self.profile == "panda" and self.recording != "idle":
            self.recording = "idle"
            self.edges.append("save")
        elif key == "backspace":
            self.recording = "idle"
            self.edges.append("discard")
        elif key in self.commands:
            self.edges.append(self.commands[key])

    def sample(self, *, now=None, forward=None, up=None, connected=True):
        if not connected:
            self.held.clear()
        held = {self.aliases.get(k, k) for k in self.held}
        v = [int(a in held) - int(b in held) for a, b in self.pairs]
        return self._emit(v[:3], v[3:], now, forward, up, connected)


class PandaOSC:
    """Position order is left-first. DualPanda.command swaps to the simulator's order once."""

    def __init__(self, hz=20, gain=1.0):
        if not 0 < hz <= 1000 or not 0 < gain <= 6:
            raise ValueError("Invalid OSC frequency or gain")
        self.linear = 0.24 / hz / 0.05 * gain
        self.angular = math.radians(60) / hz / 0.5 * gain
        self.grips = np.zeros(2, dtype=np.float32)

    def __call__(self, item):
        index = int(item.arm == "right")
        a = np.zeros((2, 7), dtype=np.float32)
        if item.connected:
            self.grips[index] = 1 if item.closed else -1
            a[index, :3] = np.array(item.translation) * self.linear
            a[index, 3:6] = np.array(item.rotation) * self.angular
        a[:, 6] = self.grips
        return a.ravel().clip(-1, 1)


class CobotIK:
    """Delegate poses to the host IK solver. Never use EEF poses as raw joint targets."""

    def __init__(self, initial, solve, *, hz=60, opening=0.04):
        self.q = np.array(initial, dtype=float, copy=True)
        if (
            self.q.shape != (14,)
            or not np.isfinite(self.q).all()
            or not 0 < hz <= 1000
            or not 0 <= opening <= 0.04
        ):
            raise ValueError("Invalid Cobot initial command, frequency or gripper")
        self.hz, self.solve, self.opening = hz, solve, opening

    def __call__(self, item):
        if not item.connected:
            return self.q.copy()
        j = 7 if item.arm == "right" else 0
        if any(item.translation) or any(item.rotation):
            new = np.array(
                self.solve(
                    item.arm,
                    self.q[j : j + 6].copy(),
                    np.array(item.translation) * 0.24 / self.hz,
                    np.array(item.rotation) * math.radians(60) / self.hz,
                )
            )
            if new.shape != (6,) or not np.isfinite(new).all():
                raise ValueError(
                    "IK must return six finite absolute joint targets in radians"
                )
            self.q[j : j + 6] = new
        self.q[j + 6] = 0.0 if item.closed else self.opening
        return self.q.copy()
