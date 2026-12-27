"""Two independent tracking trials with MuJoCo alone. No renderer or assets.

Run: python examples/mujoco/native.py --out runs/cart
"""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from sim2hand import attach, Config
from sim2hand.adapters.mujoco import MuJoCoAdapter

MODEL = """
<mujoco model="moving cart">
  <option timestep="0.002"/>
  <worldbody>
    <geom type="plane" size="2 2 .1"/>
    <body name="carriage" pos="0 0 .7">
      <joint name="slide" type="slide" axis="1 0 0" damping="16"/>
      <geom type="box" size=".06 .05 .04" mass="1"/>
      <body name="pendulum">
        <joint name="swing" type="ball" damping=".02"/>
        <geom type="capsule" fromto="0 0 0 0 0 -.35" size=".015" mass=".25"/>
      </body>
    </body>
    <body name="part" pos="0 .3 .2">
      <freejoint name="part_pose"/>
      <geom type="box" size=".04 .03 .05"/>
    </body>
  </worldbody>
  <actuator><position name="target_x" joint="slide" kp="100"/></actuator>
</mujoco>
"""


def run(model, data, out):
    host = MuJoCoAdapter(
        model,
        data,
        control_hz=20,
        task="Track the cart reference",
        controller="Cart position target in metres",
    )
    with attach(host, output=out, config=Config(record_hz=20)) as rec:
        for trial, sign in enumerate((1, -1)):
            if trial:
                mj.mj_resetData(model, data)
                rec.new_segment()
            for k in range(40):
                data.ctrl[0] = sign * 0.15 * np.sin(k * np.pi / 20)
                rec.before_step(host.q(), data.ctrl, control_id=k)
                mj.mj_step(model, data, nstep=25)
                rec.after_step(control_id=k)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model = mj.MjModel.from_xml_string(MODEL)
    run(model, mj.MjData(model), args.out)
    print("Recorded two trials. Run s2h inspect", args.out)
