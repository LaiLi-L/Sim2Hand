"""3Dconnexion reports. Packet replay is independent of live HID permissions."""

from __future__ import annotations
import struct
import time

import numpy as np

from . import Source, _unit, _vec


class SpaceMouse(Source):
    def __init__(
        self, frame="observer", *, device="spacemouse", deadzone=0.08, stale_s=0.30
    ):
        super().__init__(device, frame)
        if not 0 <= deadzone < 1 or not 0 < stale_s <= 5:
            raise ValueError("Invalid SpaceMouse deadzone or timeout")
        self.deadzone = deadzone
        self.timeout = round(stale_s * 1e9)
        self.axes = np.zeros((2, 3))
        self.when = [None, None]
        self.mask = 0
        self.last_packet = -1
        self.connected = True

    def _update(self, index, xyz, now):
        v = np.clip(np.array(xyz, dtype=float) / 350.0, -1, 1)
        self.axes[index] = (
            np.sign(v) * np.maximum(np.abs(v) - self.deadzone, 0) / (1 - self.deadzone)
        )
        self.when[index] = now

    def feed(self, packet, *, now=None):
        now = time.perf_counter_ns() if now is None else now
        if now < max(self.last_packet, self.last_ns):
            raise ValueError("Reordered HID signal")
        buf = bytes(packet)
        if not buf:
            raise ValueError("Empty report")
        flag = buf[0]
        if flag == 1 and len(buf) >= 7:
            x, y, z = struct.unpack_from("<hhh", buf, 1)
            self._update(0, (x, -y, -z), now)
            if len(buf) >= 13:
                r, p, w = struct.unpack_from("<hhh", buf, 7)
                self._update(1, (-r, -p, w), now)
        elif flag == 2 and len(buf) >= 7:
            r, p, w = struct.unpack_from("<hhh", buf, 1)
            self._update(1, (-r, -p, w), now)
        elif flag == 3 and len(buf) >= 2:
            mask = int.from_bytes(buf[1:3], "little")
            edges = mask & ~self.mask
            self.mask = mask
            for k in range(16):
                if edges & (1 << k):
                    self.edges.append(f"button_{k}")
                    if k < 2:
                        self.grip[self.arm] = k == 0
        else:
            raise ValueError("Unknown or truncated HID report")
        self.last_packet = now
        self.connected = True

    def disconnect(self):
        self.axes.fill(0.0)
        self.connected = False
        self.mask = 0
        self.when = [None, None]
        self.edges = ["disconnect"]
        self.gated = True

    def raw(self, now):
        if now < self.last_packet:
            raise ValueError("HID sample precedes report")
        a = self.axes.copy()
        for i, last in enumerate(self.when):
            if last is None or now - last > self.timeout:
                a[i] = 0
        return a

    def sample(self, *, now=None, forward=None, up=None, tool_axis=None):
        now = time.perf_counter_ns() if now is None else now
        t, r = self.raw(now)
        # Physical right maps to keyboard D. The historical sign calibration is applied once.
        t[0] *= -1
        r[0] *= -1
        t[np.abs(t) < [0.20, 0.20, 0.14]] = 0
        tilt = np.where(np.abs(r[:2]) >= 0.20, r[:2], 0.0)
        omega = np.zeros(3)
        if not np.any(t):
            if np.any(tilt):
                t[:2] = tilt
            elif abs(r[2]) >= 0.30:
                if tool_axis is None:
                    raise ValueError(
                        "Tool-axis twist requires the current tool axis in the world frame"
                    )
                omega = _unit(_vec(tool_axis)) * r[2]
        if self.frame == "observer":
            t = t[[1, 0, 2]]
        return self._emit(t, omega, now, forward, up, self.connected)

    def poll(self, device, *, max_reports=64, **pose):
        """Read an already-open nonblocking handle owned by the host. Do not claim device discovery."""
        if max_reports < 1:
            raise ValueError("Positive report limit required")
        try:
            for _ in range(max_reports):
                packet = device.read(64)
                if not packet:
                    break
                self.feed(packet)
            else:
                self.disconnect()
                self.edges.append("input_overrun")
        except (OSError, IOError):
            self.disconnect()
        return self.sample(**pose)
