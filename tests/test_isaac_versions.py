"""Camera call shapes, ownership and model lookup without importing Kit."""

import gc
from pathlib import Path
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from sim2hand.adapters.isaac import sensor_api as api
from sim2hand.adapters.isaac.panda_model import BUNDLE, MODEL, locate
from sim2hand.adapters.isaac.portable import _ObservedBody
from sim2hand.doctor import _camera_api


class Camera45:
    def __init__(self, prim_path, name, resolution):
        self.prim_path = prim_path
        self.events = []
        self._render_product = SimpleNamespace(
            destroy=lambda: self.events.append("release")
        )
        self._rgb_annotator = SimpleNamespace(detach=lambda: self.events.append("rgb"))
        self._fabric_time_annotator = SimpleNamespace(
            detach=lambda: self.events.append("clock")
        )

    def initialize(self, physics_sim_view=None):
        self.events.append("auto")

    def set_horizontal_aperture(self, value):
        self.events.append(value)

    def get_rgb(self):
        return np.zeros((12, 16, 3), dtype=np.uint8)

    def get_intrinsics_matrix(self):
        return np.eye(3)


class Camera5(Camera45):
    def __init__(self, prim_path, name, resolution, annotator_device=None):
        assert annotator_device == "cpu"
        super().__init__(prim_path, name, resolution)
        self._custom_annotators = {"rgb": True}

    def initialize(self, physics_sim_view=None, attach_rgb_annotator=False):
        assert attach_rgb_annotator is True
        self.events.append("explicit")

    def set_horizontal_aperture(self, value, maintain_square_pixels=False):
        assert maintain_square_pixels is True
        super().set_horizontal_aperture(value)

    def get_rgb(self, device=None):
        assert device == "cpu"
        return SimpleNamespace(numpy=lambda: np.ones((12, 16, 3), dtype=np.uint8))

    def get_intrinsics_matrix(self, device=None, backend_utils_cls=None):
        assert device == "cpu"
        return np.eye(3)

    def remove_rgb_from_frame(self):
        self.events.append("rgb")

    def destroy(self):
        self.events.append("release")


@pytest.mark.parametrize("cls,init", [(Camera45, "auto"), (Camera5, "explicit")])
def test_camera_lifecycle_and_no_bound_method_retained(cls, init):
    cam = api.create(cls, prim_path="/World/Camera", name="front", resolution=(16, 12))
    ref = weakref.ref(cam)
    api.initialize(cam)
    api.aperture(cam, 2.0)
    np.testing.assert_array_equal(api.intrinsics(cam), np.eye(3))
    assert api.read_rgb(cam).shape == (12, 16, 3)
    api.detach(cam)
    api.destroy(cam)
    assert cam.events == [init, 2.0, "rgb", "clock", "release"]
    if cls is Camera45:
        assert cam._render_product is None
    del cam
    gc.collect()
    assert ref() is None


def test_modern_sensor_error_is_not_swallowed():
    class Broken(Camera5):
        def get_rgb(self, device=None):
            raise TypeError("readback failed")

    with pytest.raises(TypeError, match="readback failed"):
        api.read_rgb(Broken("path", "camera", (32, 32), "cpu"))


@pytest.mark.parametrize(
    "version,marker",
    [
        ("4.5.0", "automatic"),
        ("5.0.0", "CPU"),
        ("5.1.0-rc", "CPU"),
        ("6.3.0", "compatibility"),
        (None, "detect"),
    ],
)
def test_launcher_hint(version, marker):
    assert marker in _camera_api(version)


@pytest.mark.parametrize(
    "root,ext",
    [
        ("", "exts/isaacsim.asset.importer.urdf-2.4"),
        ("Lib/site-packages/isaacsim", "extsDeprecated/omni.importer.urdf"),
        (
            "lib/python3.11/site-packages/isaacsim",
            "extscache/isaacsim.asset.importer.urdf",
        ),
    ],
)
def test_lookup_near_selected_launcher(tmp_path, monkeypatch, root, ext):
    monkeypatch.delenv("S2H_FRANKA_DESCRIPTION", raising=False)
    monkeypatch.delenv("ISAAC_PATH", raising=False)
    target = tmp_path / root / ext / BUNDLE
    (target / MODEL).parent.mkdir(parents=True)
    (target / MODEL).touch()
    assert locate(tmp_path / Path("bin/python")) == target


def test_observed_body_replay_quaternion():
    class View:
        count = 1

        def set_transforms(self, data, index):
            assert (
                data.dtype == np.float32
                and index.tolist() == [0]
                and index.dtype == np.int32
            )
            self.buffer = data

        def get_transforms(self):
            return self.buffer

    view = View()
    world = SimpleNamespace(
        physics_sim_view=SimpleNamespace(create_rigid_body_view=lambda _: view)
    )
    obj = _ObservedBody(world, "/World/Body")
    obj.set_world_pose([1, 2, 3], [0.5, -0.5, 0.5, 0.5])
    np.testing.assert_array_equal(view.buffer, [[1, 2, 3, -0.5, 0.5, 0.5, 0.5]])
    p, q = obj.get_world_pose()
    np.testing.assert_array_equal(p, [1, 2, 3])
    np.testing.assert_array_equal(q, [0.5, -0.5, 0.5, 0.5])
