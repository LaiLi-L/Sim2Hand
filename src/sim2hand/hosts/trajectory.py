"""Owned Kit loop for the standalone CSV runner, invoked via capture_host."""

import os
import sys


def main():
    path, sha, variant, width, hz, task = sys.argv[1:]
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
        import numpy as np
        from sim2hand import Config, attach
        from sim2hand.adapters.isaac.desk import Desk
        from sim2hand.adapters.isaac.panda import PandaDesk
        from sim2hand.controls import read_csv
        from sim2hand.storage import digest

        if digest(path) != sha:
            raise ValueError("Control CSV changed during launch")
        host = (
            PandaDesk(camera_width=int(width))
            if variant == "panda"
            else Desk(variant, camera_width=int(width))
        )
        lower, upper = [], []
        for arm, indices in zip(host.arms, host.indices):
            limits = arm.dof_properties
            lower.extend(limits["lower"][indices])
            upper.extend(limits["upper"][indices])
        names = host.describe()["action_names"]
        config = Config(preset="minimal", record_hz=float(hz))
        with attach(host, config=config) as rec:
            rec.desc["task"] = task
            rec.desc["controls_sha256"] = sha
            for i, target in enumerate(read_csv(path, names)):
                invalid = np.flatnonzero(
                    (target < np.array(lower) - 1e-7)
                    | (target > np.array(upper) + 1e-7)
                )
                if invalid.size:
                    k = invalid[0]
                    raise ValueError(
                        f"Control {i + 1}, {names[k]} outside [{lower[k]}, {upper[k]}]"
                    )
                rec.before_step(host.q(), target, control_id=i)
                host.apply(target)
                host.step()
                rec.after_step(control_id=i)
            if digest(path) != sha:
                raise ValueError("Control CSV changed during simulation")
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
