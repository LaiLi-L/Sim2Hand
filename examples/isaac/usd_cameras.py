"""Use two authored USD cameras and a local texture, without creating camera sensors.

s2h doctor --probe-scene --host examples/isaac/usd_cameras.py --out runs/cell-probe
s2h capture examples/isaac/usd_cameras.py --out runs/cell
s2h render runs/cell --out runs/cell-rgb
"""

import argparse
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def author_views(host):
    """Only for this example. With existing Camera prims, pass their paths directly."""
    from pxr import Gf, UsdGeom
    from sim2hand.geometry import camera_pose

    views = []
    for (name, path), spec in zip(
        (("table-eye", "/Cell/TableCam"), ("finger_cam", "/Cell/Crane/wrist/Optics")),
        host.cameras,
        strict=True,
    ):
        camera = UsdGeom.Camera.Define(host.stage, path)
        camera.CreateHorizontalApertureAttr(20.0)
        camera.CreateVerticalApertureAttr(15.0)
        camera.CreateFocalLengthAttr(20 * spec["fx_px"] / 320)
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.005, 10))
        pose = camera_pose(dict(spec, parent="world"), {})
        camera.AddTranslateOp().Set(Gf.Vec3d(*pose[:3].tolist()))
        camera.AddOrientOp().Set(Gf.Quatf(*pose[3:].tolist()))
        views.append(dict(id=name, prim=path, resolution=[320, 240]))
    return views


def record(host, folder, episodes):
    import numpy as np
    from PIL import Image
    from pxr import Sdf, UsdLux
    from isaacsim.core.utils.types import ArticulationAction

    import sim2hand as s2h
    from sim2hand.adapters.isaac import IsaacAdapter

    # Deliberately short-lived source texture. Replay must use the copy in the bundle.
    texture = folder / "dome.png"
    Image.new("RGB", (48, 24), (210, 214, 223)).save(texture)
    light = UsdLux.DomeLight(host.stage.GetPrimAtPath("/Cell/Light"))
    light.CreateTextureFileAttr(Sdf.AssetPath(texture.as_posix()))
    adapter = IsaacAdapter.from_scene(
        host.world,
        host.robot,
        None,
        author_views(host),
        portable=True,
        control_hz=60,
        asset_roots=[folder],
        task="Move the crane over two parts",
        controller="Absolute joint positions in metres",
    )
    with s2h.attach(adapter, config=s2h.Config(record_hz=20, preset="minimal")) as rec:
        for segment in range(episodes):
            if segment:
                host.world.reset()
                rec.new_segment()
            for k in range(96):
                x = (-1) ** segment * 0.14 * np.cos(np.pi * k / 48)
                cmd = np.array([x, -0.07, 0, 0, 0], np.float32)
                rec.before_step(adapter.q(), cmd, control_id=k)
                host.robot.apply_action(ArticulationAction(joint_positions=cmd))
                host.world.step(render=False)
                host.world.step(render=False)
                rec.after_step(control_id=k)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--episodes",
        type=int,
        default=1,
        help="Repeat after a real World.reset, alternating direction",
    )
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("Choose a positive episode count")
    sys.argv = sys.argv[:1]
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
        import my_cell

        with TemporaryDirectory() as folder:
            record(my_cell.build_scene(app), Path(folder), args.episodes)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
