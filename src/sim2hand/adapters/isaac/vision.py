"""Kit-only camera lifecycle. Create a group only when pixels are required."""

import io
import time

import numpy as np

from ...geometry import angle_deg, camera_pose, state_error


class FrameMeter:
    """Count NEW_FRAME notifications, distinct from readbacks and host render calls."""

    def __init__(self):
        import omni.usd
        from omni.syntheticdata import _syntheticdata

        self.counts = {}
        self.engine = _syntheticdata.acquire_syntheticdata_interface()
        self.subscription = (
            omni.usd.get_context()
            .get_rendering_event_stream()
            .create_subscription_to_pop_by_type(
                int(omni.usd.StageRenderingEventType.NEW_FRAME),
                self._event,
                name="s2h.meter",
            )
        )

    def _event(self, event):
        path = str(
            self.engine.parse_rendered_simulation_event(
                event.payload["product_path_handle"], event.payload["results"]
            )[0]
        )
        self.counts[path] = self.counts.get(path, 0) + 1

    def close(self):
        self.subscription = None


class CameraGroup:
    tolerances = np.array([0.001, 0.001, 0.001, 0.5])
    compare = staticmethod(state_error)

    def __init__(self, host, specs, *, subframes=2):
        import omni.replicator.core as rep
        import omni.usd
        from omni.syntheticdata import _syntheticdata

        self.rep = rep
        self.host = host
        if hasattr(host, "compare"):
            from .rigid import TOLERANCE

            self.compare = host.compare
            self.tolerances = np.asarray(TOLERANCE)
        self.specs = []
        self.subframes = subframes
        self.devices = {}
        self.frames = {}
        self.products = {}
        self.engine = _syntheticdata.acquire_syntheticdata_interface()
        self.subscription = (
            omni.usd.get_context()
            .get_rendering_event_stream()
            .create_subscription_to_pop_by_type(
                int(omni.usd.StageRenderingEventType.NEW_FRAME),
                self._event,
                name="s2h.acquired",
            )
        )
        try:
            self.add(specs)
        except BaseException:
            self.close()
            raise

    def add(self, specs):
        from isaacsim.sensors.camera import Camera

        self.specs.extend(specs)
        for spec in specs:
            name = spec["id"]
            key = (
                name
                if "-" not in name and not name.startswith("hyphen_")
                else "hyphen_" + name.encode("ascii").hex()
            )
            path = "/World/S2H_" + key
            existing = self.host.stage.GetPrimAtPath(path)
            if existing:
                raise ValueError(f"Camera path collides with a scene prim: {path}")
            cam = Camera(
                prim_path=path,
                name=name,
                resolution=tuple(spec["resolution"]),
                annotator_device="cpu",
            )
            self.devices[name] = cam
            cam.initialize(attach_rgb_annotator=True)
            self._lens(cam, spec)
            self.products[cam.get_render_product_path()] = name
            self.frames[name] = 0

    @staticmethod
    def _lens(cam, spec):
        near, far = spec.get("clip_m", (0.005, 10.0))
        cam.set_clipping_range(near_distance=near, far_distance=far)
        cam.set_horizontal_aperture(2.0, maintain_square_pixels=True)
        cam.set_focal_length(2.0 * spec["fx_px"] / spec["resolution"][0])

    def retarget(self, spec):
        """Rebind a single offline product. The next view still needs a full warm-up."""
        if len(self.devices) != 1 or len(self.products) != 1:
            raise ValueError("Reuse requires exactly one camera and render product")
        if tuple(self.specs[0]["resolution"]) != tuple(spec["resolution"]):
            raise ValueError("Start a new worker when the render size changes")
        previous, cam = next(iter(self.devices.items()))
        name = spec["id"]
        self._lens(cam, spec)
        path = cam.get_render_product_path()
        if self.products.get(path) != previous:
            raise RuntimeError("Camera changed its render product")
        self.devices = {name: cam}
        self.products[path] = name
        self.frames = {name: self.frames[previous]}
        self.specs = [spec]

    def _event(self, event):
        path = self.engine.parse_rendered_simulation_event(
            event.payload["product_path_handle"], event.payload["results"]
        )[0]
        if path in self.products:
            self.frames[self.products[path]] += 1

    def place(self, state):
        mounts = dict(zip(self.host.mount_names, state.get("mounts", ()), strict=True))
        poses = {}
        for spec in self.specs:
            name = spec["id"]
            target = camera_pose(spec, mounts)
            cam = self.devices[name]
            cam.set_world_pose(
                position=target[:3], orientation=target[3:], camera_axes="usd"
            )
            p, q = cam.get_world_pose(camera_axes="usd")
            poses[name] = np.r_[p, q]
            if (
                np.linalg.norm(p - target[:3]) > 0.0002
                or angle_deg(q, target[3:]) > 0.05
            ):
                raise RuntimeError(f"{name} camera pose differs from expected mount")
        return poses

    def step(self):
        self.rep.orchestrator.step(
            rt_subframes=self.subframes, delta_time=0.0, pause_timeline=False
        )

    def read(self, state, *, warmup=False, attempts=6):
        """Wait for a matching render product event and real pixels without advancing physics."""
        measured = self.host.snapshot()
        measured["mounts"] = self.host.measure_mounts()
        initial_error = self.compare(state, measured)
        if not np.all(initial_error <= self.tolerances):
            raise RuntimeError(
                f"State before rendering outside thresholds: {initial_error}"
            )
        pose = self.place(measured)
        before = self.host.stamp()
        old = dict(self.frames)
        start = time.perf_counter()
        outputs = {}
        for trial in range(attempts):
            self.step()
            if self.host.stamp() != before:
                raise RuntimeError(
                    f"Frozen render changed physics: {before} -> {self.host.stamp()}"
                )
            for spec in self.specs:
                name = spec["id"]
                cam = self.devices[name]
                rgb = cam.get_rgb(device="cpu")
                w, h = spec["resolution"]
                if (
                    rgb is None
                    or rgb.shape != (h, w, 3)
                    or not rgb.any()
                    or self.frames[name] <= old[name]
                ):
                    continue
                if rgb.dtype != np.uint8:
                    raise RuntimeError(f"Unexpected {name} pixel type {rgb.dtype}")
                outputs[name] = dict(
                    rgb=np.array(rgb, copy=True),
                    frame_id=self.frames[name],
                    pose=pose[name],
                    attempts=trial + 1,
                )
            if len(outputs) == len(self.devices):
                break
        if len(outputs) != len(self.devices):
            raise TimeoutError(
                f"No fresh complete render, received {list(outputs)}, counters {self.frames}, prior {old}"
            )
        readback = self.host.snapshot()
        readback["mounts"] = self.host.measure_mounts()
        errors = np.maximum(initial_error, self.compare(state, readback))
        if not np.all(errors <= self.tolerances):
            raise RuntimeError(f"State readback outside thresholds: {errors}")
        for obs in outputs.values():
            obs.update(
                elapsed=time.perf_counter() - start,
                errors=errors,
                physics_delta=self.host.stamp().physics_step - before.physics_step,
                time_delta=self.host.stamp().sim_time - before.sim_time,
            )
        return outputs

    def warm(self, state, n):
        for _ in range(n):
            self.read(state, warmup=True)
        for spec in self.specs:
            cam = self.devices[spec["id"]]
            x = np.asarray(cam.get_intrinsics_matrix(device="cpu"))
            w, h = spec["resolution"]
            target = np.array(
                [[spec["fx_px"], 0, w / 2], [0, spec["fx_px"], h / 2], [0, 0, 1.0]]
            )
            if not np.allclose(x, target, atol=0.01):
                raise ValueError(f"Lens mismatch {x} vs {target}")
            limits = spec.get("clip_m", (0.005, 10.0))
            if not np.allclose(cam.get_clipping_range(), limits, rtol=1e-5, atol=1e-8):
                raise ValueError(f"Clipping range mismatch for {spec['id']}")

    def close(self):
        self.subscription = None
        # Stop every reader before deleting a product. Kit 5.1 shares graph nodes
        # across cameras and leaves two subscriptions plus ReferenceTime on pause.
        cameras = list(reversed(self.devices.values()))
        for cam in cameras:
            cam.pause()
            for attr in ("_stage_open_callback", "_timer_reset_callback"):
                if hasattr(cam, attr):
                    setattr(cam, attr, None)
        for cam in cameras:
            if "rgb" in getattr(cam, "_custom_annotators", {}):
                cam.remove_rgb_from_frame()
            clock = getattr(cam, "_fabric_time_annotator", None)
            if clock is not None:
                clock.detach()
        for cam in cameras:
            cam.destroy()
            self.host.stage.RemovePrim(cam.prim_path)
        self.devices.clear()


def encode(rgb, quality=90):
    from PIL import Image

    with io.BytesIO() as io_buffer:
        Image.fromarray(rgb).save(
            io_buffer, format="JPEG", quality=quality, subsampling=0
        )
        return np.frombuffer(io_buffer.getvalue(), dtype=np.uint8)
