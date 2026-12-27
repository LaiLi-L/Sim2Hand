"""A separate user's Python scene. Run directly in Isaac, then pass --restorer to s2h render."""

import argparse
import os
from pathlib import Path
import sys


def build_scene(app):
    # All Kit imports occur after the caller has started SimulationApp.
    import numpy as np
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import FixedCuboid, DynamicCuboid
    from pxr import UsdLux
    from sim2hand.adapters.isaac.desk import _rig
    from sim2hand.adapters.isaac.rigid import RigidScene

    world = World(stage_units_in_meters=1.0, physics_dt=1 / 120, rendering_dt=1 / 60)
    stage = omni.usd.get_context().get_stage()
    UsdLux.DomeLight.Define(stage, "/Cell/Light").CreateIntensityAttr(980.0)
    world.scene.add(
        FixedCuboid(
            prim_path="/Cell/Workbench",
            name="workbench",
            size=1.0,
            scale=np.array([0.93, 0.68, 0.05]),
            position=np.array([0.0, 0.0, -0.025]),
            color=np.array([0.2, 0.32, 0.24]),
        )
    )
    # Reuse one mechanical component. The host is free to supply its own SingleArticulation.
    robot = world.scene.add(_rig(stage, "/Cell/Crane", 0.0, (0.34, 0.16, 0.76)))
    objects = {}
    for name, x, color in (
        ("Mint", -0.112, [0.01, 0.85, 0.74]),
        ("Gold", 0.132, [1.0, 0.6, 0.01]),
    ):
        objects[name] = world.scene.add(
            DynamicCuboid(
                prim_path="/Cell/" + name,
                name=name,
                size=0.052,
                mass=0.035,
                position=np.array([x, -0.065, 0.028]),
                color=np.array(color),
            )
        )
    world.reset()
    for _ in range(24):
        world.step(render=False)

    def camera(name, parent, offset, aim, focal):
        return dict(
            id=name,
            parent=parent,
            resolution=[320, 240],
            projection="pinhole",
            fx_px=focal,
            offset=offset,
            look_at=aim,
            mode="deferred",
            consumers=["training"],
        )

    specs = [
        camera("cell", "world", [0.41, -0.74, 0.58], [0.0, 0.0, 0.102], 244.0),
        camera("claw", "carriage_tip", [0.0, -0.17, 0.025], [0.0, 0.0, -0.115], 143.0),
    ]
    return RigidScene.from_scene(
        world,
        robot,
        objects,
        specs,
        mounts={"carriage_tip": "wrist"},
        restorer=__file__,
        assets={"rig": Path(sys.modules[_rig.__module__].__file__)},
        units=["m"] * 5,
        control_hz=60,
        task="Move the crane above the two blocks",
        controller="Absolute positions in metres, in native joint order",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--site", type=Path)
    args = p.parse_args()
    site = args.site.resolve() if args.site else None
    output = args.out.resolve()
    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp

    app = SimulationApp(
        dict(
            headless=True,
            multi_gpu=False,
            disable_viewport_updates=True,
            extra_args=[
                "--/app/extensions/registryEnabled=false",
                "--/app/vulkan=" + ("false" if os.name == "nt" else "true"),
            ],
        )
    )
    try:
        if site:
            sys.path.append(str(site))
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
        from isaacsim.core.utils.types import ArticulationAction
        import numpy as np
        import sim2hand as s2h

        host = build_scene(app)
        with s2h.attach(host, preset="minimal", output=output) as rec:
            for k in range(180):
                command = np.zeros(5, dtype=np.float32)
                command[host.robot.dof_names.index("slide_x")] = 0.11 * np.sin(
                    k * np.pi / 90
                )
                command[host.robot.dof_names.index("slide_y")] = -0.14 * min(1, k / 40)
                rec.before_step(host.robot.get_joint_positions(), command, control_id=k)
                host.robot.apply_action(ArticulationAction(joint_positions=command))
                for _ in range(2):
                    host.world.step(render=False)
                rec.after_step(control_id=k)
        print("Recorded", rec.samples, flush=True)
    finally:
        app.close()


if __name__ == "__main__":
    main()
