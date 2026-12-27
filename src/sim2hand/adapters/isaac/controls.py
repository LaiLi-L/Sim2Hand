"""Optional Kit input for the public Cartesian desk. Device semantics live in devices/."""

from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

from ...devices import Keyboard, replay


class CartesianTargets:
    """An example of a host controller. Targets in metres, no rotational DOFs."""

    def __init__(self):
        self.q = np.zeros((2, 5), dtype=float)

    def __call__(self, item):
        if item.connected:
            if any(item.rotation):
                raise ValueError("The public Cartesian desk has no rotational DOF")
            arm = self.q[int(item.arm == "right")]
            arm[:3] = np.clip(
                arm[:3] + np.array(item.translation) * 0.003,
                [-0.285, -0.24, -0.14],
                [0.285, 0.14, 0.03],
            )
            arm[3:] = (-0.0215, 0.0215) if item.closed else (0, 0)
        return self.q.copy().ravel()


class Inputs:
    def __init__(self, app, host, job, stack):
        self.host = host
        self.app = app
        self.controller = CartesianTargets()
        self.out = stack.enter_context(
            (Path(job["out"]) / "input.jsonl").open("x", encoding="utf-8")
        )
        self.interactive = job.get("keyboard", False)
        self.started = False
        if not self.interactive:
            self.rows = replay(job["intents"])
            stack.callback(self.rows.close)
            return
        import carb.input
        import omni.appwindow

        self.kb = Keyboard("cobot")
        self.carb = carb.input
        self.device = omni.appwindow.get_default_app_window().get_keyboard()
        service = carb.input.acquire_input_interface()
        sub = service.subscribe_to_keyboard_events(self.device, self.event)
        stack.callback(service.unsubscribe_to_keyboard_events, self.device, sub)
        self.t0 = time.perf_counter()

    def event(self, event, *args):
        flags = self.carb.KeyboardEventType
        if event.type not in (flags.KEY_PRESS, flags.KEY_RELEASE):
            return True
        key = event.input.name.lower()
        if key not in (
            "w",
            "a",
            "s",
            "d",
            "q",
            "e",
            "g",
            "h",
            "space",
            "backspace",
            "tab",
            "escape",
            "up",
            "left",
            "down",
            "right",
        ):
            return True
        self.kb.key(key, event.type == flags.KEY_PRESS)
        return False

    def sample(self):
        from omni.kit.viewport.utility import get_active_viewport
        from pxr import UsdGeom

        view = get_active_viewport()
        if view is None:
            raise InterruptedError("Viewport closed")
        pose = UsdGeom.XformCache().GetLocalToWorldTransform(
            self.host.stage.GetPrimAtPath(view.camera_path)
        )
        r = np.asarray(pose)[:3, :3]
        return self.kb.sample(forward=-r[2], up=r[1])

    def read(self):
        if self.interactive:
            while True:
                item = self.sample()
                if (
                    not self.app.is_running()
                    or "discard" in item.edges
                    or "exit" in item.edges
                ):
                    raise InterruptedError(
                        "Discarded by operator. The partial recording remains unpublished."
                    )
                if "save" in item.edges:
                    return None
                if self.kb.recording == "recording":
                    self.started = True
                    break
                if time.perf_counter() - self.t0 > 120:
                    raise TimeoutError(
                        "Press Space in the Kit window within two minutes to record"
                    )
                before = self.host.stamp()
                self.host.world.render()
                if self.host.stamp() != before:
                    raise RuntimeError("Waiting for input advanced physics")
                time.sleep(0.02)
        else:
            item = next(self.rows, None)
            if item is None:
                return None
        print(json.dumps(asdict(item), separators=(",", ":")), file=self.out)
        return self.controller(item), item.seq
