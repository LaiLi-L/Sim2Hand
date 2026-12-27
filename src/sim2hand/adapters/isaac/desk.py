"""Self-contained dual Cartesian pick-and-place rig, authored at runtime in metres.

All movable links are real PhysX bodies. Two force-driven slides per gripper
pinch the free cube. No fixed attachment, teleport or scripted object movement
is used in the task. A separate diagnostic mode exercises image alignment.
"""

import numpy as np

from ...session import Stamp
from . import pose

VERSION = "cartesian_desk_1"
CUBE = np.array([-0.161, -0.045, 0.026])
GOAL = np.array([0.004, 0.082])
HOME = np.array([[-0.25, 0.085, 0.189], [0.25, 0.085, 0.189]])
FINGER_HALF = 0.007
NAMES = ("slide_x", "slide_y", "lift", "jaw_a", "jaw_b")
CAMS = ("high", "left", "right")
WIDTHS = (320, 640, 960, 1280)


def training_views(variant="desk", width=320):
    """Change only pixel density. Keep the optical field, mounts and viewport fixed."""
    if type(width) is not int or width not in WIDTHS:
        raise ValueError(f"Use a public desk width in {WIDTHS}")
    if variant == "panda":
        from .handover import training_views as panda_views

        return panda_views(width)
    return specs(variant, width, 3 * width // 4)


def specs(variant="desk", width=320, height=240):
    mounts = (
        ("world", "left_tool", "right_tool")
        if variant == "desk"
        else ("world", "port_beam", "starboard_beam")
    )
    result = [
        dict(
            id=name,
            parent=mount,
            offset=pos,
            look_at=target,
            resolution=[width, height],
            fx_px=fx * width / 320,
            projection="pinhole",
            axes="USD -Z forward, +Y up",
            consumers=["training"],
            mode="deferred",
        )
        for name, mount, pos, target, fx in zip(
            CAMS,
            mounts,
            [[0, -0.79, 0.74], [0.016, -0.22, 0.025], [-0.05, -0.22, 0.025]],
            [[0, 0, 0.105], [0.016, -0.055, -0.14], [-0.05, -0.055, -0.14]],
            [290, 150, 150],
        )
    ]
    if variant == "bench":
        result[0].update(
            offset=[-0.58, -0.68, 0.6], look_at=[0, 0, 0.07], fx_px=240 * width / 320
        )
        for cam in result[1:]:
            cam["offset"][1:] = [-0.24, -0.045]
            cam["look_at"][1:] = [-0.04, -0.205]
    return result


def smooth(t, a, b):
    x = min(1.0, max(0.0, (t - a) / (b - a)))
    return x * x * (3 - 2 * x)


def scripted(k, diagnostic=False, shuttle=False):
    """60 Hz host targets, canonical order independent of PhysX DOF enumeration."""
    cycle, k = divmod(k, 400) if shuttle else (0, k)
    t = k / 60
    q = np.zeros((2, 5))
    if diagnostic:
        q[0, 0] = 0.11 * smooth(t, 0.35, 1.2)
        q[0, 3:] = np.array([-0.02, 0.02]) * (
            smooth(t, 9.4, 9.8) - smooth(t, 9.9, 10.3)
        )
        q[1, 0] = -0.125 * smooth(t, 10.4, 11.3)
    else:
        src, dst = (GOAL, CUBE[:2]) if cycle % 2 else (CUBE[:2], GOAL)
        q[0, :2] = (src - HOME[0, :2]) * (1 if cycle else smooth(t, 0.2, 1.15)) + (
            dst - src
        ) * smooth(t, 3.1, 4.45)
        q[0, 2] = -0.111 * (
            smooth(t, 1.2, 1.95)
            - smooth(t, 2.5, 3.05)
            + smooth(t, 4.55, 5.2)
            - smooth(t, 5.8, 6.45)
        )
        pinch = 0.0215 * (smooth(t, 2, 2.4) - smooth(t, 5.3, 5.7))
        q[0, 3:] = [-pinch, pinch]
        q[1, :2] = np.array([-0.055, -0.09]) * (1 if cycle else smooth(t, 5.9, 6.65))
    return q.reshape(-1)


def _rig(stage, root, x0, color):
    from pxr import Gf, UsdGeom, UsdPhysics, PhysxSchema
    from isaacsim.core.prims import SingleArticulation
    from isaacsim.core.api.materials import PhysicsMaterial
    from isaacsim.core.utils.stage import get_current_stage
    from pxr import UsdShade

    assert get_current_stage() == stage
    UsdGeom.Xform.Define(stage, root)
    mat = PhysicsMaterial(
        prim_path=root + "/Pad",
        static_friction=2.0,
        dynamic_friction=1.8,
        restitution=0.0,
    )
    positions = {}

    def link(name, xyz, dims, rgb, mass, contact=False):
        path = root + "/" + name
        xf = UsdGeom.Xform.Define(stage, path)
        xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, xyz)))
        body = xf.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body)
        PhysxSchema.PhysxRigidBodyAPI.Apply(body).CreateDisableGravityAttr(True)
        UsdPhysics.MassAPI.Apply(body).CreateMassAttr(mass)
        UsdPhysics.MassAPI(body).CreateDiagonalInertiaAttr(
            Gf.Vec3f(
                *[
                    float(mass * (dims[(j + 1) % 3] ** 2 + dims[(j + 2) % 3] ** 2) / 12)
                    for j in range(3)
                ]
            )
        )
        mesh = UsdGeom.Cube.Define(stage, path + "/Shape")
        mesh.CreateSizeAttr(1.0)
        mesh.AddScaleOp().Set(Gf.Vec3f(*dims))
        mesh.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
        if contact:
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
            api = PhysxSchema.PhysxCollisionAPI.Apply(mesh.GetPrim())
            api.CreateContactOffsetAttr(0.001)
            api.CreateRestOffsetAttr(0.0)
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
                mat.material, UsdShade.Tokens.weakerThanDescendants, "physics"
            )
        positions[path] = np.array(xyz)
        return path

    def slide(name, base, child, axis, lo, hi, finger=False):
        joint = UsdPhysics.PrismaticJoint.Define(stage, root + "/" + name)
        joint.CreateBody0Rel().SetTargets([base])
        joint.CreateBody1Rel().SetTargets([child])
        joint.CreateAxisAttr(axis)
        off = positions[child] - positions[base]
        joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float, off)))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0))
        joint.CreateLowerLimitAttr(lo)
        joint.CreateUpperLimitAttr(hi)
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(1250.0 if finger else 8500.0)
        drive.CreateDampingAttr(15.0 if finger else 135.0)
        drive.CreateMaxForceAttr(25.0 if finger else 200.0)
        drive.CreateTargetPositionAttr(0.0)

    y, z = HOME[0, 1:]
    dark = (0.05, 0.09, 0.12)
    rail = link("base", [x0, 0.267, 0.30], [0.46, 0.038, 0.04], dark, 1.0)
    j = UsdPhysics.FixedJoint.Define(stage, root + "/anchor")
    j.CreateBody1Rel().SetTargets([rail])
    j.CreateLocalPos0Attr(Gf.Vec3f(*map(float, positions[rail])))
    UsdPhysics.ArticulationRootAPI.Apply(j.GetPrim())
    api = PhysxSchema.PhysxArticulationAPI.Apply(j.GetPrim())
    api.CreateEnabledSelfCollisionsAttr(False)
    api.CreateSolverPositionIterationCountAttr(16)
    api.CreateSolverVelocityIterationCountAttr(4)
    carriage = link(
        "carriage", [x0, 0.128, 0.285], [0.038, 0.39, 0.028], (0.5, 0.58, 0.65), 0.22
    )
    slide("slide_x", rail, carriage, "X", -0.285, 0.285)
    beam = link("beam", [x0, y, 0.267], [0.062, 0.068, 0.044], color, 0.15)
    slide("slide_y", carriage, beam, "Y", -0.24, 0.14)
    wrist = link("wrist", [x0, y, z], [0.124, 0.042, 0.032], color, 0.18)
    slide("lift", beam, wrist, "Z", -0.14, 0.03)
    rod = UsdGeom.Cube.Define(stage, wrist + "/Rod")
    rod.CreateSizeAttr(1.0)
    rod.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.123))
    rod.AddScaleOp().Set(Gf.Vec3f(0.023, 0.023, 0.23))
    rod.CreateDisplayColorAttr([Gf.Vec3f(0.25, 0.33, 0.39)])
    for sign, name in [(1, "a"), (-1, "b")]:
        pad = link(
            "pad_" + name,
            [x0 + sign * 0.047, y, z - 0.042],
            [0.014, 0.032, 0.052],
            dark,
            0.045,
            True,
        )
        slide(
            "jaw_" + name,
            wrist,
            pad,
            "X",
            -0.034 if sign > 0 else 0.0,
            0.0 if sign > 0 else 0.034,
            True,
        )
    return SingleArticulation(prim_path=root, name=root.split("/")[-1])


class ArmPair:
    """Shared clock and the Isaac 5.1 link readback for the built-in rigs."""

    def stamp(self):
        return Stamp(
            self.tick,
            float(self.world.current_time),
            int(self.world.current_time_step_index),
        )

    def q(self):
        return np.concatenate(
            [a.get_joint_positions()[idx] for a, idx in zip(self.arms, self.indices)]
        )

    def measure_mounts(self):
        """Isaac 5.1 compatibility boundary. PhysX link transforms end in xyzw."""
        observed = []
        for arm, index in zip(self.arms, self.link_indices):
            link = np.asarray(
                arm._articulation_view._physics_view.get_link_transforms()
            )[0, index]
            observed.append(link[[0, 1, 2, 6, 3, 4, 5]])
        return np.array(observed, dtype=float)


class Desk(ArmPair):
    def __init__(self, variant="desk", diagnostic=False, seed=1, camera_width=320):
        from isaacsim.core.api import World
        from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid, VisualCuboid
        from isaacsim.core.api.materials import PhysicsMaterial
        from isaacsim.core.utils.types import ArticulationAction
        from pxr import UsdLux
        import omni.usd

        self.variant, self.diagnostic, self.seed = variant, diagnostic, seed
        self.Action = ArticulationAction
        self.world = world = World(
            stage_units_in_meters=1, physics_dt=1 / 120, rendering_dt=1 / 60
        )
        self.stage = stage = omni.usd.get_context().get_stage()
        self.robot_ids = (
            ["Left", "Right"] if variant == "desk" else ["Port", "Starboard"]
        )
        self.specs = training_views(variant, camera_width)
        self.cube_id = "Target" if variant == "desk" else "Parcel"
        self.mount_names = [s["parent"] for s in self.specs[1:]]
        UsdLux.DomeLight.Define(stage, "/World/Skylight").CreateIntensityAttr(900.0)
        world.scene.add(
            FixedCuboid(
                prim_path="/World/Table",
                name="table",
                size=1.0,
                scale=np.array([1.08, 0.74, 0.05]),
                position=np.array([0.0, 0.0, -0.025]),
                color=np.array([0.15, 0.21, 0.245]),
            )
        )

        def decoration(name, pos, dims, color):
            world.scene.add(
                VisualCuboid(
                    prim_path="/World/" + name,
                    name=name,
                    position=np.array(pos, dtype=float),
                    size=1.0,
                    scale=np.array(dims),
                    color=np.array(color),
                )
            )

        for side in (-1, 1):
            decoration(
                "edge" + str(side + 1),
                [side * 0.48, 0.267, 0.15],
                [0.036, 0.036, 0.30],
                [0.08, 0.11, 0.15],
            )
            for axis in (0, 1):
                off = np.eye(2)[axis] * 0.047 * side
                decoration(
                    f"goal{side + 1}_{axis}",
                    [*(GOAL + off), 0.0003],
                    [0.006, 0.10, 0.0005] if axis == 0 else [0.10, 0.006, 0.0005],
                    [0.04, 0.85, 0.29],
                )
        material = PhysicsMaterial(
            "/World/Rubber", static_friction=1.8, dynamic_friction=1.6, restitution=0.0
        )
        self.cube = world.scene.add(
            DynamicCuboid(
                prim_path="/World/" + self.cube_id,
                name="cube",
                size=0.05,
                mass=0.035,
                position=CUBE.copy(),
                color=np.array([1.0, 0.045, 0.015]),
                physics_material=material,
            )
        )
        self.parts = [self.cube]
        self.cube.set_contact_offset(0.001)
        self.cube.set_rest_offset(0.0)
        self.arms = [
            world.scene.add(_rig(stage, "/World/" + name, float(HOME[k, 0]), color))
            for k, (name, color) in enumerate(
                zip(self.robot_ids, [(0.02, 0.55, 0.62), (0.78, 0.53, 0.05)])
            )
        ]
        from isaacsim.core.api.sensors import RigidContactView

        self.contacts = RigidContactView(
            "/World/" + self.cube_id,
            [
                "/World/" + self.robot_ids[0] + "/pad_a",
                "/World/" + self.robot_ids[0] + "/pad_b",
                "/World/Table",
            ],
            disable_stablization=False,
        )
        if diagnostic:
            from isaacsim.core.api.objects import VisualSphere

            self.marker = world.scene.add(
                VisualSphere(
                    prim_path="/World/Calibration",
                    name="calibration",
                    radius=0.016,
                    position=np.array([-0.32, -0.068, 0.053]),
                    color=np.array([1.0, 0.0, 0.85]),
                )
            )
        world.reset()
        self.contacts.initialize()
        self.indices = [
            np.array([arm.dof_names.index(n) for n in NAMES], dtype=np.int32)
            for arm in self.arms
        ]
        link_name = "wrist" if variant == "desk" else "beam"
        self.link_indices = [
            arm._articulation_view.get_link_index(link_name) for arm in self.arms
        ]
        for _ in range(24):
            world.step(render=False)
        self.start_tick = int(world.current_time_step_index)
        self.tick = 0
        self.version = "5.1"
        self.touch = np.zeros(3, dtype=np.int32)

    def describe(self):
        names = [r + "/" + n for r in self.robot_ids for n in NAMES]
        return dict(
            backend="isaac",
            profile=VERSION,
            version=self.version,
            variant=self.variant,
            diagnostic=self.diagnostic,
            task="Wrist alignment diagnostic"
            if self.diagnostic
            else "Pick the red cube and place it inside the green square",
            seed=self.seed,
            joints=names,
            action_names=names,
            units=["m"] * 10,
            frame="world xyz (m) + wxyz",
            objects=[self.cube_id] + (["Calibration"] if self.diagnostic else []),
            mounts=self.mount_names,
            cameras=self.specs,
            physics_dt=1 / 120,
            controller="absolute prismatic drive targets (m); hold two physics ticks",
            clock=dict(
                hz=60,
                source="control",
                quality="World.current_time + current_time_step_index",
            ),
            capabilities=dict(
                read=True, restore=True, render=True, physical_clock=True
            ),
            asset=dict(kind="procedural", version=VERSION),
            event_names=["pad A contact", "pad B contact", "table contact"],
        )

    def snapshot(self):
        q = self.q()
        obj = pose(self.cube)
        mounts = np.c_[
            HOME + q.reshape(2, 5)[:, :3], np.tile([1.0, 0.0, 0.0, 0.0], (2, 1))
        ]
        if self.variant == "bench":
            mounts[:, 2] = 0.267
        objects = (
            np.stack([obj, pose(self.marker)]) if self.diagnostic else obj[None, :]
        )
        velocity = np.concatenate(
            [
                *(
                    a.get_joint_velocities()[idx]
                    for a, idx in zip(self.arms, self.indices)
                ),
                self.cube.get_linear_velocity(),
                self.cube.get_angular_velocity(),
            ]
        )
        return dict(
            q=q,
            root=np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
            objects=objects,
            mounts=mounts,
            events=self.touch,
            velocity=velocity,
        )

    def set_velocity(self, v):
        if v.shape != (16,):
            raise ValueError("Expected 10 joint velocities and 6 free body velocities")
        for arm, idx, vel in zip(self.arms, self.indices, v[:10].reshape(2, 5)):
            arm.set_joint_velocities(vel.astype(np.float32), joint_indices=idx)
        self.cube.set_linear_velocity(v[10:13].astype(np.float32))
        self.cube.set_angular_velocity(v[13:].astype(np.float32))

    def apply(self, action):
        for arm, idx, target in zip(
            self.arms, self.indices, np.asarray(action).reshape(2, 5)
        ):
            arm.apply_action(
                self.Action(
                    joint_positions=target.astype(np.float32), joint_indices=idx
                )
            )

    def step(self):
        self.touch.fill(0)
        for _ in range(2):
            self.world.step(render=False)
            force = self.contacts.get_contact_force_matrix(dt=1 / 120)
            self.touch |= (np.linalg.norm(force[0], axis=-1) > 0.01).astype(np.int32)
        self.tick += 1
        if self.diagnostic:
            t = self.tick / 60
            phase = np.clip((t - 1.3) / 4, 0, 2)
            x = -0.32 + 0.64 * (1 - abs(phase - 1))
            self.marker.set_world_pose(position=np.array([x, -0.068, 0.053]))

    def restore(self, state):
        import omni.physx

        for arm, idx, q in zip(self.arms, self.indices, state["q"].reshape(2, 5)):
            arm.set_joint_positions(q.astype(np.float32), joint_indices=idx)
            arm.set_joint_velocities(np.zeros(5, dtype=np.float32), joint_indices=idx)
        for item, x in zip(
            [self.cube] + ([self.marker] if self.diagnostic else []), state["objects"]
        ):
            item.set_world_pose(position=x[:3], orientation=x[3:])
        self.world.physics_sim_view.update_articulations_kinematic()
        omni.physx.get_physx_interface().update_transformations(
            True, True, False, False
        )
