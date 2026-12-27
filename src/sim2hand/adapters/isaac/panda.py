"""Franka Panda pair, two unrestrained parts and contact-based handovers."""

import numpy as np

from . import pose
from . import handover as task
from .desk import ArmPair
from .panda_model import appearance, arm, bind, fingerprint, locate
from .rigid import compare_rigid


def _studio(stage):
    from pxr import Gf, UsdLux, UsdGeom

    sky = UsdLux.DomeLight.Define(stage, "/World/Sky")
    sky.CreateIntensityAttr(810.0)
    sky.CreateColorAttr(Gf.Vec3f(0.82, 0.90, 1.0))
    for name, xyz, power, rgb in (
        ("Key", (-0.82, -0.85, 1.83), 1770, (1.0, 0.96, 0.87)),
        ("Rim", (0.61, 1.15, 1.51), 1650, (0.71, 0.87, 1.0)),
        ("Fill", (0.05, -1.68, 0.59), 1020, (0.98, 0.98, 1.0)),
    ):
        light = UsdLux.RectLight.Define(stage, "/World/" + name)
        light.CreateWidthAttr(1.5)
        light.CreateHeightAttr(0.8)
        light.CreateIntensityAttr(float(power))
        light.CreateColorAttr(Gf.Vec3f(*rgb))
        light.AddTranslateOp().Set(Gf.Vec3d(*xyz))
        light.AddOrientOp().Set(
            Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, -1), -Gf.Vec3d(*xyz)).GetQuat())
        )

    slate = appearance(stage, "Slate", (0.060, 0.086, 0.110), 0.61)
    ink = appearance(stage, "Ink", (0.012, 0.023, 0.035), 0.45, 0.18)
    steel = appearance(stage, "Brushed", (0.36, 0.43, 0.47), 0.31, 0.67)
    frost = appearance(stage, "Index", (0.45, 0.54, 0.58), 0.51)
    decals = [
        appearance(stage, "AmberLine", (1.0, 0.35, 0.035)),
        appearance(stage, "TealLine", (0.034, 0.78, 0.67)),
    ]

    def mark(name, pos, dims, mat, cylinder=False):
        path = "/World/Bench/" + name
        if cylinder:
            item = UsdGeom.Cylinder.Define(stage, path)
            item.CreateRadiusAttr(float(dims[0]))
            item.CreateHeightAttr(float(dims[1]))
        else:
            item = UsdGeom.Cube.Define(stage, path)
            item.CreateSizeAttr(1.0)
        item.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
        if not cylinder:
            item.AddScaleOp().Set(Gf.Vec3f(*map(float, dims)))
        bind(item.GetPrim(), mat)

    bind(stage.GetPrimAtPath("/World/Table"), slate)
    mark("ShadowGap", (0, 0, -0.063), (1.696, 0.9, 0.026), ink)
    mark("Edge", (0, 0, -0.088), (1.72, 0.92, 0.025), steel)
    mark("Plinth", (0, 0, -0.39), (1.51, 0.77, 0.58), ink)
    mark(
        "Floor",
        (0, 0, -0.71),
        (240, 240, 0.05),
        appearance(stage, "Floor", (0.019, 0.029, 0.045), 0.72),
    )
    backdrop = appearance(stage, "Backdrop", (0.025, 0.043, 0.066), 0.88)
    for i, sign in enumerate((1, -1)):
        mark(f"WallY{i}", (0, sign * 2.6, -0.03), (6.4, 0.05, 1.66), backdrop)
        mark(f"WallX{i}", (sign * 3.1, 0, -0.03), (0.05, 5.4, 1.66), backdrop)
    for i, (x, y, _) in enumerate(task.BASE):
        mark(f"Plate{i}", (x, y, 0.004), (0.166, 0.008), ink, True)
        for j, theta in enumerate(np.arange(8) * np.pi / 4 + 0.19):
            mark(
                f"Pin{i}_{j}",
                (x + 0.147 * np.cos(theta), y + 0.147 * np.sin(theta), 0.008),
                (0.005, 0.002),
                steel,
                True,
            )
    for j, (x, y) in enumerate(np.vstack([task.SOURCE, task.TARGET])):
        mat = frost if j < 2 else decals[j - 2]
        for m, sx in enumerate((-1, 1)):
            for n, sy in enumerate((-1, 1)):
                k = f"Socket{j}_{m}_{n}"
                mark(
                    k + "X",
                    (x + sx * 0.110, y + sy * 0.047, 0.00018),
                    (0.052, 0.004, 0.0003),
                    mat,
                )
                mark(
                    k + "Y",
                    (x + sx * 0.134, y + sy * 0.034, 0.00018),
                    (0.004, 0.027, 0.0003),
                    mat,
                )
        mark(f"Code{j}", (x, y - 0.060, 0.00018), (0.061, 0.005, 0.0003), decals[j % 2])
    for j in range(29):
        mark(
            f"Rule{j}",
            ((j - 14) * 0.05, -0.413, 0.0001),
            (0.0015, 0.02 if j % 4 == 2 else 0.008, 0.00015),
            frost,
        )
    for j in range(2):
        mark(
            f"Lane{j}", (0, 0.30 * (1 - 2 * j), 0.0001), (0.0017, 0.112, 0.00015), steel
        )


def _part(world, stage, index, material):
    from pxr import Gf, UsdGeom
    from isaacsim.core.api.objects import DynamicCuboid

    name = task.PARTS[index]
    path = "/World/" + name
    color = [(1.0, 0.188, 0.016), (0.007, 0.49, 0.425)][index]
    item = world.scene.add(
        DynamicCuboid(
            prim_path=path,
            name=name,
            size=1.0,
            scale=np.array(task.SIZE),
            mass=0.035,
            position=np.array([*task.SOURCE[index], task.Z + 0.001]),
            color=np.array(color),
            physics_material=material,
        )
    )
    item.set_contact_offset(0.0008)
    item.set_rest_offset(0.0)
    bind(
        stage.GetPrimAtPath(path), appearance(stage, name + "Paint", color, 0.34, 0.14)
    )
    for i, x in enumerate([-0.255, 0.255]):
        stripe = UsdGeom.Cube.Define(stage, path + f"/Band{i}")
        stripe.CreateSizeAttr(1.0)
        stripe.AddTranslateOp().Set(Gf.Vec3d(x, 0, 0))
        stripe.AddScaleOp().Set(Gf.Vec3f(0.021, 1.003, 1.003))
        bind(stripe.GetPrim(), appearance(stage, "Band", (0.96, 0.92, 0.80)))
    return item


class PandaDesk(ArmPair):
    variant = "panda"
    version = "5.1"
    robot_ids = ["PandaL", "PandaR"]
    mount_names = task.MOUNTS
    viewport = ([0.22, -1.73, 1.08], [0.0, 0.0, 0.276])
    angular = np.array(task.UNITS) == "rad"
    command = staticmethod(task.scripted)

    def __init__(self, diagnostic=False, seed=1, camera_width=320):
        from isaacsim.core.api import World
        from isaacsim.core.api.objects import FixedCuboid, VisualSphere
        from isaacsim.core.api.materials import PhysicsMaterial
        from isaacsim.core.api.sensors import RigidContactView
        from isaacsim.core.utils.types import ArticulationAction
        import omni.usd

        folder = locate()
        self.asset = fingerprint(folder)
        self.diagnostic, self.seed = diagnostic, seed
        self.Action = ArticulationAction
        self.specs = task.training_views(camera_width)
        self.world = world = World(
            stage_units_in_meters=1, physics_dt=1 / 120, rendering_dt=1 / 60
        )
        self.stage = stage = omni.usd.get_context().get_stage()
        world.scene.add(
            FixedCuboid(
                prim_path="/World/Table",
                name="table",
                size=1.0,
                scale=np.array([1.72, 0.92, 0.05]),
                position=np.array([0.0, 0.0, -0.025]),
                color=np.array([0.06, 0.086, 0.110]),
            )
        )
        _studio(stage)
        pad = PhysicsMaterial(
            "/World/Grip", static_friction=2.0, dynamic_friction=1.8, restitution=0.0
        )
        self.parts = [_part(world, stage, i, pad) for i in range(2)]
        self.targets0 = task.scripted(0, diagnostic).reshape(2, 9)
        self.arms = [
            world.scene.add(arm(folder, stage, "/World/" + name, i, q, pad))
            for i, (name, q) in enumerate(zip(self.robot_ids, self.targets0))
        ]
        filters = [
            f"/World/{name}/panda_{side}finger"
            for name in self.robot_ids
            for side in ("left", "right")
        ]
        self.contacts = [
            RigidContactView(
                "/World/" + name, filters + ["/World/Table"], disable_stablization=False
            )
            for name in task.PARTS
        ]
        self.items = list(self.parts)
        if diagnostic:
            self.marker = world.scene.add(
                VisualSphere(
                    prim_path="/World/Calibration",
                    name="calibration",
                    radius=0.014,
                    position=np.array([-0.120, 0.12, 0.10]),
                    color=np.array([1.0, 0.0, 0.85]),
                )
            )
            self.items.append(self.marker)
        world.reset()
        for sensor in self.contacts:
            sensor.initialize()
        self.indices = [
            np.array([a.dof_names.index(n) for n in task.JOINTS], dtype=np.int32)
            for a in self.arms
        ]
        self.link_indices = [
            a._articulation_view.get_link_index("panda_hand") for a in self.arms
        ]
        for a, idx, q in zip(self.arms, self.indices, self.targets0):
            a.set_joint_positions(q.astype(np.float32), joint_indices=idx)
            a.set_joint_velocities(np.zeros(9, dtype=np.float32), joint_indices=idx)
        self.apply(self.targets0)
        for _ in range(30):
            world.step(render=False)
        self.tick = 0
        self.start_tick = int(world.current_time_step_index)
        self.touch = np.zeros((2, 2, 5), dtype=np.int32)

    def describe(self):
        names = [r + "/" + j for r in self.robot_ids for j in task.JOINTS]
        return dict(
            backend="isaac",
            profile=task.PROFILE,
            version=self.version,
            variant=self.variant,
            diagnostic=self.diagnostic,
            seed=self.seed,
            joints=names,
            action_names=names,
            units=task.UNITS,
            frame="world xyz (m) + wxyz",
            mounts=self.mount_names,
            objects=task.PARTS + (["Calibration"] if self.diagnostic else []),
            cameras=self.specs,
            physics_dt=1 / 120,
            controller="absolute joint positions in rad and m, two physics steps per command",
            task="Panda camera calibration"
            if self.diagnostic
            else "Pass each part between two Panda arms and sort by color",
            clock=dict(
                hz=60,
                source="control",
                quality="World.current_time + current_time_step_index",
            ),
            capabilities=dict(
                read=True, restore=True, render=True, physical_clock=True
            ),
            asset=self.asset,
            event_names=task.EVENT_NAMES,
        )

    def compare(self, state, actual):
        return compare_rigid(state, actual, self.angular)

    def snapshot(self):
        v = [a.get_joint_velocities()[idx] for a, idx in zip(self.arms, self.indices)]
        for item in self.parts:
            v.extend([item.get_linear_velocity(), item.get_angular_velocity()])
        return dict(
            q=self.q(),
            root=np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
            objects=np.stack([pose(item) for item in self.items]),
            mounts=self.measure_mounts(),
            events=self.touch.ravel(),
            velocity=np.concatenate(v),
        )

    def set_velocity(self, v):
        if v.shape != (30,):
            raise ValueError("Expected 18 joint and 12 workpiece velocities")
        for a, idx, q in zip(self.arms, self.indices, v[:18].reshape(2, 9)):
            a.set_joint_velocities(q.astype(np.float32), joint_indices=idx)
        for item, q in zip(self.parts, v[18:].reshape(2, 6)):
            item.set_linear_velocity(q[:3].astype(np.float32))
            item.set_angular_velocity(q[3:].astype(np.float32))

    def apply(self, action):
        for a, idx, q in zip(self.arms, self.indices, np.asarray(action).reshape(2, 9)):
            a.apply_action(
                self.Action(joint_positions=q.astype(np.float32), joint_indices=idx)
            )

    def step(self):
        for substep in self.touch:
            self.world.step(render=False)
            for row, sensor in zip(substep, self.contacts):
                force = sensor.get_contact_force_matrix(dt=1 / 120)
                row[:] = (np.linalg.norm(force[0], axis=-1) > 0.01).astype(np.int32)
        self.tick += 1
        if self.diagnostic:
            # Sweep through the free region between the grippers. Move only
            # the calibration target, never a grasped part or a training label.
            phase = np.clip(self.tick / 60 - 1.4, 0, 6)
            x = 0.12 - 0.24 * abs(phase % 2 - 1)
            self.marker.set_world_pose(
                position=np.array([x, 0.12 + 0.019 * np.sin(np.pi * phase), 0.10])
            )

    def restore(self, state):
        import omni.physx

        for a, idx, q in zip(self.arms, self.indices, state["q"].reshape(2, 9)):
            a.set_joint_positions(q.astype(np.float32), joint_indices=idx)
            a.set_joint_velocities(np.zeros(9, dtype=np.float32), joint_indices=idx)
        for item, x in zip(self.items, state["objects"], strict=True):
            item.set_world_pose(position=x[:3], orientation=x[3:])
        self.world.physics_sim_view.update_articulations_kinematic()
        omni.physx.get_physx_interface().update_transformations(
            True, True, False, False
        )
