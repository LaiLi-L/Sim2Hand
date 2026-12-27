"""Opt-in single-articulation reconstruction. The launcher must explicitly choose trusted code."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from ...geometry import angle_deg
from ...inspect import require
from ...storage import digest
from . import IsaacAdapter

PROFILE = "isaac_rigid_v1"
TOLERANCE = (0.005, 0.001, 0.001, 0.5)


class RigidScene(IsaacAdapter):
    """Rigid links, optional free bodies, explicitly named mounts. No deformable state."""

    def __init__(
        self,
        world,
        robot,
        objects,
        camera_specs,
        *,
        mounts,
        restorer,
        units,
        assets=None,
        task="",
        control_hz=None,
        controller="host",
        action_names=None,
    ):
        super().__init__(
            world,
            robot,
            objects,
            camera_specs,
            units=units,
            task=task,
            profile=PROFILE,
            control_hz=control_hz,
            controller=controller,
            action_names=action_names,
        )
        require(
            len(units) == len(self.desc["joints"]) and set(units) <= {"m", "rad"},
            "Specify m or rad per DOF",
        )
        require(
            isinstance(mounts, dict) and "world" not in mounts,
            "Supply {camera mount ID: rigid link name}",
        )
        import omni.usd

        self.stage = omni.usd.get_context().get_stage()
        self.mount_names = list(mounts)
        self.links = [
            robot._articulation_view.get_link_index(k) for k in mounts.values()
        ]
        require(
            all(k is not None and k >= 0 for k in self.links), "Unresolved camera link"
        )
        require(
            all(s["parent"] in ("world", *self.mount_names) for s in camera_specs),
            "Unregistered camera parent",
        )
        self.angular = np.asarray(units) == "rad"
        asset = dict(
            kind="trusted_python_factory",
            sha256=digest(restorer),
            files={k: digest(p) for k, p in (assets or {}).items()},
        )
        self.desc.update(
            mounts=self.mount_names,
            mount_links=mounts,
            asset=asset,
            diagnostic=False,
            version="Isaac standalone",
            actor=str(robot.prim_path),
            body_paths={k: str(v.prim_path) for k, v in self.objects.items()},
        )
        self.desc["capabilities"].update(restore=True, render=True, action_replay=False)

    def measure_mounts(self):
        if not self.links:
            return np.empty((0, 7))
        raw = np.asarray(
            self.robot._articulation_view._physics_view.get_link_transforms()
        )[0, self.links]
        return raw[:, [0, 1, 2, 6, 3, 4, 5]].astype(float)

    def snapshot(self):
        state = super().snapshot()
        if self.links:
            state["mounts"] = self.measure_mounts()
        return state

    def restore(self, state):
        import omni.physx

        # A factory must load the *recorded* fixed base, not relocate it on every frame.
        # For a moving base the measured pose determines whether relocation is necessary.
        current = self.snapshot()["root"]
        root = state["root"]
        if (
            np.linalg.norm(current[:3] - root[:3]) > 1e-6
            or angle_deg(current[3:], root[3:]) > 0.001
        ):
            self.robot.set_world_pose(position=root[:3], orientation=root[3:])
        self.robot.set_joint_positions(state["q"].astype(np.float32))
        self.robot.set_joint_velocities(np.zeros_like(state["q"], dtype=np.float32))
        for entity, p in zip(self.objects.values(), state.get("objects", [])):
            entity.set_world_pose(position=p[:3], orientation=p[3:])
        self.world.physics_sim_view.update_articulations_kinematic()
        omni.physx.get_physx_interface().update_transformations(
            True, True, False, False
        )

    def compare(self, state, actual):
        return compare_rigid(state, actual, self.angular)


def compare_rigid(state, actual, angular):
    delta = np.abs(state["q"] - actual["q"])
    pairs = [(state["root"], actual["root"])]
    for key in ("mounts", "objects", "other_roots"):
        if key in state:
            require(state[key].shape == actual[key].shape, "Changed " + key)
            pairs.extend(zip(state[key], actual[key]))
    return np.array(
        [
            delta[angular].max(initial=0),
            delta[~angular].max(initial=0),
            max(np.linalg.norm(x[:3] - y[:3]) for x, y in pairs),
            max(angle_deg(x[3:], y[3:]) for x, y in pairs),
        ]
    )


def validate_factory(scene, explicit):
    """Never infer an executable path from the recorded data or a GUI recipe."""
    require(
        scene["profile"] == PROFILE and explicit is not None,
        "Pass --restorer pointing to your locally reviewed Python scene builder",
    )
    path = Path(explicit).resolve(strict=True)
    require(
        path.is_file()
        and path.suffix == ".py"
        and digest(path) == scene["asset"]["sha256"],
        "Restorer differs from capture. Restore the original source file.",
    )
    return path


def load_factory(app, path, expected):
    """Run the explicitly chosen factory only inside the isolated Kit worker."""
    path = Path(path).resolve(strict=True)
    require(path.suffix == ".py" and digest(path) == expected, "Scene builder changed")
    spec = importlib.util.spec_from_file_location("_s2h_user_scene", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    host = module.build_scene(app)
    require(isinstance(host, RigidScene), "build_scene(app) must return a RigidScene")
    require(host.describe()["asset"]["sha256"] == expected, "Mismatched scene builder")
    return host


def load_scene(app, scene, explicit):
    path = validate_factory(scene, explicit)
    host = load_factory(app, path, scene["asset"]["sha256"])
    require(
        host.describe() == scene,
        "Scene builder, resources, entities, clock or mount declarations changed",
    )
    return host
