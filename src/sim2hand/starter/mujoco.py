"""Reach a target with a planar arm. Run python mujoco.py --out runs/arm."""

import argparse
from pathlib import Path
import sys

MODEL = """
<mujoco model="planar reach">
  <option timestep="0.002"/>
  <worldbody>
    <site name="target" pos=".20 .25 .05" size=".018" rgba="1 .55 .1 1"/>
    <body name="upper" pos="0 0 .05">
      <joint name="shoulder" axis="0 0 1" damping=".8"/>
      <geom type="capsule" fromto="0 0 0 .25 0 0" size=".018" mass=".30"/>
      <body name="forearm" pos=".25 0 0">
        <joint name="elbow" axis="0 0 1" damping=".22"/>
        <geom type="capsule" fromto="0 0 0 .20 0 0" size=".014" mass=".18"/>
        <site name="tip" pos=".20 0 0" size=".01" rgba=".02 .75 .7 1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="shoulder_target" joint="shoulder" kp="18"/>
    <position name="elbow_target" joint="elbow" kp="8"/>
  </actuator>
</mujoco>
"""


def record(model, data, out):
    import mujoco as mj
    import numpy as np
    import sim2hand as s2h
    from sim2hand.adapters.mujoco import MuJoCoAdapter

    adapter = MuJoCoAdapter(
        model,
        data,
        control_hz=20,
        task="Reach the orange target",
        controller="Joint position targets in radians",
    )
    goal = np.array([np.pi / 2, -np.pi / 2])
    with s2h.attach(adapter, output=out, config=s2h.Config(record_hz=20)) as rec:
        for k in range(60):
            data.ctrl[:] = goal * (1 - np.cos(np.pi * min(k / 40, 1))) / 2
            rec.before_step(adapter.q(), data.ctrl, control_id=k)
            mj.mj_step(model, data, nstep=25)
            rec.after_step(control_id=k)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    # This script shares its filename with the engine. Import the installed package.
    here = Path(__file__).resolve().parent
    original = sys.path
    try:
        sys.path = [p for p in original if Path(p).resolve() != here]
        import mujoco as mj
    except ModuleNotFoundError as exc:
        if exc.name != "mujoco":
            raise
        parser.error("Install MuJoCo in this environment: python -m pip install mujoco")
    finally:
        sys.path = original

    model = mj.MjModel.from_xml_string(MODEL)
    record(model, mj.MjData(model), args.out)
    print("Recorded 60 controls in", args.out)


if __name__ == "__main__":
    main()
