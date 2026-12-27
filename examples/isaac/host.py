"""Standalone host-owned capture for Isaac Sim 5.1."""

import argparse
import os
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--headless", action="store_true")
    p.add_argument(
        "--site",
        type=Path,
        help="Optional site-packages of a Python environment matching Kit's ABI",
    )
    args = p.parse_args()
    path = args.out.resolve()
    site = args.site.resolve() if args.site else None
    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp

    app = SimulationApp(
        dict(
            headless=args.headless,
            width=640,
            height=480,
            multi_gpu=False,
            disable_viewport_updates=args.headless,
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
        import sim2hand as s2h
        import numpy as np
        from sim2hand.adapters.isaac.desk import Desk, scripted
        from isaacsim.core.utils.viewports import set_camera_view

        # This scene constructs the rigs, object and controller but no training products.
        scene = Desk()
        if not args.headless:
            set_camera_view(
                eye=np.array([0.0, -1.18, 0.83]), target=np.array([0.0, 0.0, 0.1])
            )
        preset = "minimal" if args.headless else "low-vram"
        initial = scene.stamp()
        with s2h.attach(scene, preset=preset, output=path) as rec:
            for k in range(420):
                if not app.is_running():
                    raise InterruptedError("Window closed")
                q = scene.q()
                u = scripted(k)
                rec.before_step(q, u, control_id=k)
                scene.apply(u)
                scene.step()
                rec.after_step(control_id=k)
                if not args.headless and k % 4 == 3:
                    scene.world.render()
        if (
            scene.stamp().physics_step - initial.physics_step != 840
            or rec.samples != 35
        ):
            raise RuntimeError("Unexpected host counts")
        print("Host: 840 physics steps, 420 commands, 35 samples", flush=True)
    finally:
        app.close()


if __name__ == "__main__":
    main()
