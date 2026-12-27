"""Attach to an existing World. Import after SimulationApp when hosting in Isaac."""

import numpy as np

from ...session import Stamp
from .cameras import pinhole as pinhole


def as_numpy(value):
    """Read CPU arrays or an existing tensor without importing a tensor framework."""
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    return np.asarray(value.numpy() if hasattr(value, "numpy") else value)


def pose(entity):
    p, q = entity.get_world_pose()
    return np.concatenate((as_numpy(p), as_numpy(q))).astype(np.float64)


class IsaacAdapter:
    """Default single-articulation bridge. More complex hosts may implement the same 3 methods."""

    @classmethod
    def from_scene(cls, world, robot, objects, camera_specs, **options):
        if options.pop("portable", False):
            from .portable import PortableScene

            if cls is not IsaacAdapter:
                raise ValueError("Choose one restoration method")
            return PortableScene(world, robot, objects, camera_specs, **options)
        return cls(world, robot, objects, camera_specs, **options)

    def __init__(
        self,
        world,
        robot,
        objects,
        camera_specs,
        *,
        control_hz=None,
        units=None,
        action_names=None,
        profile="isaac_joint_positions",
        task="",
        controller="host",
        clock="control",
    ):
        if not isinstance(objects, dict):
            raise TypeError("Supply {stable_id: object} for all dynamic objects")
        self.world, self.robot, self.objects = world, robot, dict(objects)
        self.cameras = list(camera_specs)
        self.dt = float(world.get_physics_dt())
        if (
            not np.isfinite(self.dt)
            or self.dt <= 0
            or (
                control_hz is not None
                and (
                    isinstance(control_hz, bool)
                    or not np.isfinite(control_hz)
                    or control_hz <= 0
                )
            )
        ):
            raise ValueError("Use a positive physics dt and control frequency")
        self.stride = 1 if control_hz is None else round(1 / (self.dt * control_hz))
        if self.stride < 1 or (
            control_hz and abs(control_hz * self.stride * self.dt - 1) > 1e-6
        ):
            raise ValueError(
                "Provide a custom timestamp adapter for variable control ratios"
            )
        self.origin = int(world.current_time_step_index)
        names = list(robot.dof_names)
        if not names:
            raise ValueError("Initialize the robot before attaching")
        self.desc = dict(
            backend="isaac",
            profile=profile,
            task=task,
            controller=controller,
            joints=names,
            units=units or ["unknown"] * len(names),
            action_names=action_names or names,
            objects=list(objects),
            cameras=self.cameras,
            frame="world xyz (m) + wxyz",
            physics_dt=self.dt,
            clock=dict(
                hz=1 / self.dt if control_hz is None else float(control_hz),
                source=clock,
                quality="World.current_time",
            ),
            capabilities=dict(
                read=True,
                physical_clock=True,
                restore=False,
                render=False,
                preview="host",
            ),
        )

    def describe(self):
        return self.desc

    def rebase_clock(self):
        self.origin = int(self.world.current_time_step_index)

    def stamp(self):
        step = int(self.world.current_time_step_index)
        delta = step - self.origin
        if delta % self.stride:
            raise ValueError("Host step does not end on its declared control boundary")
        return Stamp(delta // self.stride, float(self.world.current_time), step)

    def snapshot(self):
        out = dict(q=as_numpy(self.robot.get_joint_positions()), root=pose(self.robot))
        if self.objects:
            out["objects"] = np.stack([pose(obj) for obj in self.objects.values()])
        return out
