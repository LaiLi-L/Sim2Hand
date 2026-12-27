"""Opt-in demonstration capture. Reuse Kit's visible viewport, never add a training camera."""

from pathlib import Path
import time

import numpy as np

from ...geometry import state_error
from ...storage import digest, write_json
from .vision import encode


class ViewportRecorder:
    def __init__(self, host, meter, folder):
        import omni.replicator.core as rep
        from omni.kit.viewport.utility import get_active_viewport

        view = get_active_viewport()
        if view is None or not view.render_product_path:
            raise RuntimeError("No visible Kit viewport for --save-preview")
        self.host = host
        self.directory = Path(folder) / "preview"
        self.directory.mkdir()
        self.meter = meter
        self.product = str(view.render_product_path)
        self.camera = str(view.camera_path)
        self.rep = rep
        self.buffer = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        self.buffer.attach([self.product])
        self.rows = []

    def read(self, state, sample_id=None, control=None):
        before = self.host.stamp()
        prior = self.meter.counts.get(self.product, 0)
        for trial in range(6):
            self.rep.orchestrator.step(
                rt_subframes=2, delta_time=0.0, pause_timeline=False
            )
            now = time.perf_counter_ns()
            if self.host.stamp() != before:
                raise RuntimeError("Viewport readback advanced physics")
            pixels = self.buffer.get_data()
            event = self.meter.counts.get(self.product, 0)
            if (
                event > prior
                and isinstance(pixels, np.ndarray)
                and pixels.ndim == 3
                and pixels.shape[-1] >= 3
                and pixels.size
                and pixels[:, :, :3].any()
            ):
                break
        else:
            raise RuntimeError(
                f"Missing viewport frame {self.product}, products seen {self.meter.counts}"
            )
        diff = getattr(self.host, "compare", state_error)(state, self.host.snapshot())
        if not np.all(diff <= [0.001, 0.001, 0.001, 0.5]) or pixels.dtype != np.uint8:
            raise RuntimeError("Viewport readback has unexpected state or pixel type")
        if sample_id is None:
            return
        file = self.directory / f"{sample_id:06d}.jpg"
        file.write_bytes(encode(pixels[:, :, :3], quality=88).tobytes())
        self.rows.append(
            dict(
                sample_id=sample_id,
                control_id=control,
                physics_step=before.physics_step,
                sim_time=before.sim_time,
                monotonic_ns=now,
                event=event,
                attempts=trial + 1,
                resolution=list(pixels.shape[1::-1]),
                sha256=digest(file),
                errors=diff.tolist(),
            )
        )

    def close(self):
        self.buffer.detach([self.product])
        write_json(
            self.directory / "index.json",
            dict(
                schema="s2h.preview.v1",
                product=self.product,
                camera=self.camera,
                source="Kit viewport RGB readback at post-control samples, zero physics delta",
                caveat="Explicit readback adds synchronization and encoding. Excluded from A-F.",
                samples=self.rows,
            ),
        )
