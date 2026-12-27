"""Run: s2h capture examples/isaac/portable.py --out runs/portable

The script still owns the application, scene, commands and steps. No scene factory
is required by the offline worker. Replace PandaDesk with your existing host.
"""

import argparse
import os
import sys


def make_adapter(host):
    from sim2hand.adapters.isaac import IsaacAdapter

    robots = dict(zip(host.robot_ids, host.arms))
    return IsaacAdapter.from_scene(
        host.world,
        robots,
        None,
        host.specs,
        portable=True,
        control_hz=60,
        mounts={"left_tool": "PandaL/panda_hand", "right_tool": "PandaR/panda_hand"},
        visuals={"Calibration": host.marker} if host.diagnostic else None,
        diagnostic=host.diagnostic,
        action_names=host.describe()["action_names"],
        controller="absolute joint positions, left arm first",
        task=host.describe()["task"],
    )


def record(host, steps):
    import sim2hand as s2h

    adapter = make_adapter(host)
    with s2h.attach(adapter, preset="minimal") as rec:
        for k in range(steps):
            action = host.command(k, host.diagnostic)
            rec.before_step(adapter.q(), action, control_id=k)
            host.apply(action)
            host.step()
            rec.after_step(control_id=k)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int)
    parser.add_argument(
        "--diagnostic",
        action="store_true",
        help="Track a moving marker for alignment checks",
    )
    parser.add_argument("--width", type=int, choices=(320, 1280), default=320)
    args = parser.parse_args()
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
        from sim2hand.adapters.isaac.handover import DEMO_STEPS
        from sim2hand.adapters.isaac.panda import PandaDesk

        steps = 690 if args.diagnostic else DEMO_STEPS
        record(
            PandaDesk(diagnostic=args.diagnostic, camera_width=args.width),
            steps if args.steps is None else args.steps,
        )
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
