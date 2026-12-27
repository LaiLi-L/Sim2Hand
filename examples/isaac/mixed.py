"""Optional synchronous training views for the dual Panda script.

Use s2h capture examples/isaac/mixed.py --out runs/mixed -- --live high
and s2h render runs/mixed --out runs/complete. A policy's sensors stay host-owned.
"""

import argparse
import os
import sys
from time import perf_counter_ns


def record(app, host, args):
    import numpy as np

    import sim2hand as s2h
    from sim2hand.storage import write_json
    from portable import make_adapter

    adapter = make_adapter(host)
    config = s2h.Config(preset="minimal", cameras=dict.fromkeys(args.live, "live"))
    trace, begins = [], []
    start = adapter.stamp()
    with s2h.attach(adapter, config=config, isaac_app=app) as rec:
        if args.audit:
            from pxr import UsdRender

            products = sum(
                1 for p in adapter.stage.Traverse() if p.IsA(UsdRender.Product)
            )
        for k in range(args.steps):
            if args.audit:
                begins.append(perf_counter_ns())
            action = host.command(k, False)
            rec.before_step(adapter.q(), action, control_id=k)
            host.apply(action)
            host.step()
            rec.after_step(control_id=k)
            if args.audit:
                trace.append(
                    np.r_[
                        action,
                        rec.last_state["q"],
                        rec.last_state["objects"].ravel(),
                        host.touch.ravel(),
                    ]
                )
        final = adapter.stamp()
        if final.physics_step - start.physics_step != 2 * args.steps:
            raise RuntimeError("Unexpected physics step count")
    if args.audit:
        np.savez_compressed(
            rec.path / "trace.npz",
            trace=np.stack(trace),
            begins=np.array(begins, dtype=np.int64),
        )
    write_json(
        rec.path / "mixed.json",
        dict(
            views=list(rec.live_products.values()),
            training_products=len(rec.live_products),
            samples=rec.samples,
            controls=rec.controls,
            physics_steps=final.physics_step - start.physics_step,
            sim_s=final.sim_time - start.sim_time,
            registered_products=products if args.audit else None,
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--live", choices=("high", "left", "right"), action="append", default=[]
    )
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--width", type=int, choices=(320, 1280), default=320)
    parser.add_argument(
        "--audit", action="store_true", help="Keep full-rate contact and timing data"
    )
    args = parser.parse_args()
    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp

    app = SimulationApp(
        dict(
            headless=True,
            renderer="PathTracing",
            samples_per_pixel_per_frame=8,
            denoiser=True,
            width=320,
            height=240,
            multi_gpu=False,
            active_gpu=0,
            physics_gpu=0,
            anti_aliasing=0,
            disable_viewport_updates=True,
            extra_args=[
                "--/app/extensions/registryEnabled=false",
                "--/app/vulkan="
                + ("false" if os.environ.get("S2H_GRAPHICS") == "d3d12" else "true"),
            ],
        )
    )
    try:
        import carb.settings
        from sim2hand.adapters.isaac.panda import PandaDesk

        carb.settings.get_settings().set("/omni/replicator/captureOnPlay", False)
        record(app, PandaDesk(camera_width=args.width), args)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
