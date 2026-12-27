"""Push a free block along a table. Run with s2h capture isaac.py --out runs/cell."""

import json
import os
from pathlib import Path


def build_scene():
    """Replace this function with your initialized World and SingleArticulation."""
    import numpy as np
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
    from isaacsim.core.prims import SingleArticulation
    from pxr import Gf, UsdGeom, UsdLux, UsdPhysics

    world = World(stage_units_in_meters=1.0, physics_dt=1 / 120, rendering_dt=1 / 60)
    stage = omni.usd.get_context().get_stage()
    UsdLux.DomeLight.Define(stage, "/Cell/Light").CreateIntensityAttr(980.0)
    world.scene.add(
        FixedCuboid(
            prim_path="/Cell/Table",
            name="table",
            size=1.0,
            scale=np.array([0.80, 0.49, 0.05]),
            position=np.array([0.0, 0.0, -0.025]),
            color=np.array([0.16, 0.21, 0.25]),
        )
    )
    world.scene.add(
        DynamicCuboid(
            prim_path="/Cell/Block",
            name="block",
            size=0.05,
            mass=0.06,
            position=np.array([-0.09, 0.0, 0.028]),
            color=np.array([1.0, 0.49, 0.04]),
        )
    )

    root = "/Cell/Slide"
    UsdGeom.Xform.Define(stage, root)

    def link(name, pos, dims, color):
        path = root + "/" + name
        body = UsdGeom.Xform.Define(stage, path)
        body.AddTranslateOp().Set(Gf.Vec3d(*pos))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(0.25)
        box = UsdGeom.Cube.Define(stage, path + "/Shape")
        box.CreateSizeAttr(1.0)
        box.AddScaleOp().Set(Gf.Vec3f(*dims))
        box.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        UsdPhysics.CollisionAPI.Apply(box.GetPrim())
        return path

    rail = link("rail", (0, 0.15, 0.03), (0.66, 0.04, 0.06), (0.34, 0.43, 0.52))
    bar = link("pusher", (-0.18, 0.04, 0.03), (0.028, 0.18, 0.05), (0.02, 0.75, 0.7))
    anchor = UsdPhysics.FixedJoint.Define(stage, root + "/anchor")
    anchor.CreateBody1Rel().SetTargets([rail])
    anchor.CreateLocalPos0Attr(Gf.Vec3f(0, 0.15, 0.03))
    UsdPhysics.ArticulationRootAPI.Apply(anchor.GetPrim())
    slide = UsdPhysics.PrismaticJoint.Define(stage, root + "/travel")
    slide.CreateBody0Rel().SetTargets([rail])
    slide.CreateBody1Rel().SetTargets([bar])
    slide.CreateLocalPos0Attr(Gf.Vec3f(-0.18, -0.11, 0))
    slide.CreateAxisAttr("X")
    slide.CreateLowerLimitAttr(0.0)
    slide.CreateUpperLimitAttr(0.4)
    drive = UsdPhysics.DriveAPI.Apply(slide.GetPrim(), "linear")
    drive.CreateStiffnessAttr(2500.0)
    drive.CreateDampingAttr(50.0)
    drive.CreateMaxForceAttr(50.0)
    drive.CreateTargetPositionAttr(0.0)
    robot = world.scene.add(SingleArticulation(prim_path=root, name="slide"))
    world.reset()
    for _ in range(24):
        world.step(render=False)
    return world, robot


def record(world, robot):
    import numpy as np
    from isaacsim.core.utils.types import ArticulationAction
    import sim2hand as s2h
    from sim2hand.adapters.isaac import IsaacAdapter

    path = Path(__file__).with_name("cameras.json")
    cameras = json.loads(path.read_text(encoding="utf-8-sig"))
    adapter = IsaacAdapter.from_scene(
        world,
        robot,
        None,
        cameras,
        portable=True,
        control_hz=60,
        task="Push the block along the rail",
        controller="Slide position in metres",
    )
    with s2h.attach(adapter, config=s2h.Config(record_hz=20, preset="minimal")) as rec:
        for k in range(96):
            target = 0.15 * (1 - np.cos(np.pi * min(k / 84, 1)))
            cmd = np.array([target], dtype=np.float32)
            rec.before_step(adapter.q(), cmd, control_id=k)
            robot.apply_action(ArticulationAction(joint_positions=cmd))
            for _ in range(2):
                world.step(render=False)
            rec.after_step(control_id=k)


def main():
    from isaacsim import SimulationApp

    app = SimulationApp(
        dict(
            headless=True,
            multi_gpu=False,
            disable_viewport_updates=True,
            extra_args=[
                "--/app/extensions/registryEnabled=false",
                "--/app/vulkan="
                + ("false" if os.environ.get("S2H_GRAPHICS") == "d3d12" else "true"),
            ],
        )
    )
    try:
        record(*build_scene())
    finally:
        app.close()


if __name__ == "__main__":
    main()
