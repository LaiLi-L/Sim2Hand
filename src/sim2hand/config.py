"""The resolved plan is shared by Python, the CLI and the configuration editor."""

from dataclasses import asdict, dataclass
import math
import re

# High-resolution live baselines can take tens of minutes per Kit process.
BENCHMARK_TIMEOUT_S = 5400


@dataclass(frozen=True)
class Config:
    preset: str = "low-vram"
    record_hz: float = 5
    preview_fps: float = 15
    queue_frames: int = 128
    queue_bytes: int = 8 * 1024**2
    timeout_s: float = 5
    cameras: dict | None = None
    consumers: dict | None = None

    def __post_init__(self):
        if self.preset not in ("low-vram", "minimal", "serial"):
            raise ValueError("Unknown preset")
        for name in ("record_hz", "timeout_s", "queue_frames", "queue_bytes"):
            val = getattr(self, name)
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or val <= 0
                or not math.isfinite(val)
            ):
                raise ValueError(f"Invalid {name}")
        if not all(type(x) is int for x in (self.queue_frames, self.queue_bytes)):
            raise ValueError("Queue sizes must be integers")
        if any(
            x is not None and not isinstance(x, dict)
            for x in (self.cameras, self.consumers)
        ):
            raise ValueError("Camera settings must be keyed by camera ID")
        if not math.isfinite(self.preview_fps) or self.preview_fps < 0:
            raise ValueError("Invalid preview rate")

    def resolve(self, cameras):
        cameras = list(cameras)
        if any(
            not isinstance(c, dict) or not isinstance(c.get("id"), str) for c in cameras
        ):
            raise ValueError(
                "Supply camera specifications with string IDs. Use names= to select views."
            )
        specs = {c["id"]: c for c in cameras}
        if len(specs) != len(cameras) or any(
            not isinstance(key, str)
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,96}", key)
            or re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", key, flags=re.I)
            for key in specs
        ):
            raise ValueError("Camera IDs must be unique safe names")
        if len({key.lower() for key in specs}) != len(specs):
            raise ValueError(
                "Camera IDs must be unique on case-insensitive filesystems"
            )
        overrides = self.cameras or {}
        if (set(overrides) | set(self.consumers or {})) - specs.keys():
            raise ValueError("Unknown camera override")
        out = {}
        for name, cam in specs.items():
            declared = cam.get("consumers", ["training"])
            requested_consumers = (self.consumers or {}).get(name, declared)
            if not all(
                isinstance(xs, list)
                and xs
                and all(isinstance(c, str) and c.strip() for c in xs)
                for xs in (declared, requested_consumers)
            ):
                raise ValueError(f"Declare consumers for {name}")
            consumers = list(dict.fromkeys([*declared, *requested_consumers]))
            required = any(c not in ("training", "offline") for c in consumers)
            requested = overrides.get(name, cam.get("mode", "deferred"))
            if requested not in ("live", "deferred"):
                raise ValueError(f"Unknown camera mode {requested}")
            effective = "live" if required else requested
            out[name] = dict(
                requested=requested,
                effective=effective,
                consumers=consumers,
                reason="Keep online input for " + ", ".join(consumers)
                if required
                else "Explicit setting or preset",
            )
        return dict(
            requested=asdict(self),
            cameras=out,
            conflicts=[n for n, c in out.items() if c["requested"] != c["effective"]],
            headless_requested=self.preset in ("minimal", "serial"),
            preview_requested_hz=0
            if self.preset in ("minimal", "serial")
            else self.preview_fps,
        )
