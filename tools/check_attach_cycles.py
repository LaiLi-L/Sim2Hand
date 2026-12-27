"""Run via s2h capture tools/check_attach_cycles.py --out runs/cycles.

Require fixed physics steps, no extra RenderProducts or training Camera prims
between successive attaches to the same live Isaac scene. Keep only the last run.
"""

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def cycle(app, host, adapter, i, output, names):
    from sim2hand import Config, attach
    from pxr import UsdRender, UsdGeom
    from sim2hand.runtime import _host_receipt

    def allocated():
        return {
            str(p.GetPath())
            for p in adapter.stage.Traverse()
            if p.IsA(UsdRender.Product) or p.IsA(UsdGeom.Camera)
        }

    initial = allocated()
    before = adapter.stamp()
    with attach(
        adapter,
        output=output,
        config=Config(preset="minimal", cameras=dict.fromkeys(names, "live")),
        isaac_app=app,
    ) as rec:
        if set(rec.live_products.values()) != set(names):
            raise RuntimeError("Incorrect live products")
        for k in range(24):
            idx = 24 * i + k
            action = host.command(idx, False)
            rec.before_step(adapter.q(), action, control_id=idx)
            host.apply(action)
            host.step()
            rec.after_step(control_id=idx)
    after = adapter.stamp()
    if allocated() != initial:
        raise RuntimeError(
            f"Camera resources changed at attach {i}: {allocated() ^ initial}"
        )
    if after.physics_step - before.physics_step != 48 or rec.samples != 2:
        raise RuntimeError("Unexpected physics steps or sample count")
    _host_receipt(dict(out=str(output), capture_id=rec.manifest.get("capture_id")))
    return dict(
        iteration=i,
        training_views=list(names),
        before=sorted(initial),
        after=sorted(allocated()),
        samples=rec.samples,
        physics_steps=after.physics_step - before.physics_step,
    )


def exercise(app):
    import carb.settings
    from sim2hand.adapters.isaac.panda import PandaDesk
    from sim2hand.storage import write_json

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "isaac"))
    from portable import make_adapter

    carb.settings.get_settings().set("/omni/replicator/captureOnPlay", False)
    host = PandaDesk(camera_width=320)
    adapter = make_adapter(host)
    out = Path(os.environ["S2H_OUTPUT"])
    records = []
    with TemporaryDirectory(dir=out) as temp:
        for i, names in enumerate(
            [
                ("high", "left", "right"),
                (),
                ("high",),
                ("right", "left"),
                ("high", "left", "right"),
            ]
        ):
            folder = out if i == 4 else Path(temp) / str(i)
            records.append(cycle(app, host, adapter, i, folder, names))
            print("ATTACH", records[-1], flush=True)
    write_json(out / "cycles.json", records)


def main():
    from isaacsim import SimulationApp

    app = SimulationApp(
        dict(
            headless=True,
            multi_gpu=False,
            active_gpu=0,
            renderer="PathTracing",
            samples_per_pixel_per_frame=8,
            denoiser=True,
            width=320,
            height=240,
            disable_viewport_updates=True,
            anti_aliasing=0,
            extra_args=[
                "--/app/extensions/registryEnabled=false",
                "--/app/vulkan="
                + ("false" if os.environ.get("S2H_GRAPHICS") == "d3d12" else "true"),
            ],
        )
    )
    try:
        exercise(app)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
