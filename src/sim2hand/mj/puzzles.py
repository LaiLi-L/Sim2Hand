"""Contact tasks with passive pieces. Lengths in metres, angles in radians."""

import math

import numpy as np

DIAL_Y = 0.045
RADIUS = 0.107
BAY = np.array([0.219, -0.136])
PIECES = 23


def dial_path(s):
    # Slight overtravel takes up the small clearance between the pins.
    yaw = s * (math.pi / 2 + 0.014)
    return np.array([-RADIUS * math.cos(yaw), DIAL_Y + RADIUS * math.sin(yaw)])


def dial_parts():
    marks = []
    for i in range(60):
        a = i * math.pi / 30
        length = 0.012 if i % 5 == 0 else 0.004
        material = "target" if i in (4, 5, 6) else "steel"
        marks.append(
            f'    <geom class="trim" size="{length} .0016 .001" euler="0 0 {a}" '
            f'pos="{0.171 * math.cos(a)} {DIAL_Y + 0.171 * math.sin(a)} .003" material="{material}"/>'
        )
    face = f"""
    <geom class="trim" type="cylinder" pos="0 {DIAL_Y} .0008" size=".194 .001" material="graphite"/>
    {chr(10).join(marks)}
    <geom class="trim" type="cylinder" pos=".16628 .141 .003" size=".009 .002" material="target"/>
    <site name="goal" pos=".16628 .141 .005" size=".002" rgba=".05 .65 .54 1"/>"""
    rotor = f"""
    <body name="dial" pos="0 {DIAL_Y} 0">
      <joint type="hinge" name="dial" axis="0 0 1" damping=".015" armature=".0001"/>
      <inertial mass=".25" pos="0 0 .002" diaginertia=".0014 .0014 .0028"/>
      <geom class="trim" type="cylinder" size=".15 .0014" pos="0 0 .0018" material="steel"/>
      <geom class="trim" type="cylinder" size=".146 .001" pos="0 0 .0026" material="blue"/>
      <geom class="trim" type="cylinder" size=".085 .0002" pos="0 0 .0037" material="graphite"/>
      <geom class="trim" size=".074 .006 .001" pos="-.037 .0641 .005" euler="0 0 2.0943951" material="saffron"/>
      <geom class="trim" type="cylinder" size=".011 .002" pos="-.073 .12644 .006" material="saffron"/>
      <geom class="trim" type="cylinder" size=".025 .01" pos="0 0 .01" material="steel"/>
      <geom class="trim" type="cylinder" size=".018 .002" pos="0 0 .021" material="graphite"/>
      <geom type="cylinder" size=".011 .013" pos="-.107 .031 .017" material="amber"/>
      <geom type="cylinder" size=".011 .013" pos="-.107 -.031 .017" material="amber"/>
      <geom class="trim" type="cylinder" size=".008 .0006" pos="-.107 .031 .030" material="saffron"/>
      <geom class="trim" type="cylinder" size=".008 .0006" pos="-.107 -.031 .030" material="saffron"/>
    </body>"""
    return face, rotor


def auxiliary(task, world, actuators):
    return f"""<mujoco model="Sim2Hand {task}">
  <compiler angle="radian"/>
  <option timestep=".002" integrator="implicitfast" cone="elliptic"/>
  <visual>
    <quality shadowsize="2048" offsamples="4" numslices="48" numstacks="24"/>
    <map znear=".012" zfar="8" shadowclip="1.1"/>
    <headlight ambient=".37 .37 .38" diffuse=".32 .32 .33" specular=".17 .17 .17"/>
  </visual>
  <default>
    <geom type="box" friction=".68 .002 .0001"/>
    <default class="trim">
      <geom contype="0" conaffinity="0" density="0"/>
    </default>
  </default>
  <asset>
    <material name="base" rgba=".08 .115 .155 1" specular=".31"/>
    <material name="graphite" rgba=".15 .20 .25 1" specular=".16"/>
    <material name="steel" rgba=".53 .61 .68 1" specular=".55"/>
    <material name="enamel" rgba=".85 .89 .92 1" specular=".34"/>
    <material name="cobalt" rgba=".055 .30 .86 1" specular=".43"/>
    <material name="orange" rgba="1 .37 .035 1" specular=".45"/>
    <material name="green" rgba=".05 .87 .68 1" emission=".22"/>
  </asset>
  <worldbody>
    <light pos="-.35 -.25 1.5" dir=".34 .28 -1" directional="true" diffuse=".52 .50 .47"/>
    <light pos=".3 .6 .9" dir="-.24 -.5 -1" castshadow="false" diffuse=".15 .17 .2"/>
    <geom class="trim" type="plane" size="0 0 .01" pos="0 0 -.152" rgba=".052 .069 .084 1"/>
{world}
  </worldbody>
  <actuator>
{actuators}
  </actuator>
  <keyframe><key name="home"/></keyframe>
</mujoco>
"""


def tilt_path(t):
    """Open-loop setpoints. The two dividers leave gaps at opposite ends."""
    x = 0.185 if t < 0.85 else 0.055
    y = 0.215 if t < 0.218 or 0.66 <= t < 0.89 else (-0.215 if 0.33 <= t < 0.555 else 0)
    if t >= 0.8875:
        y = 0.135
    return np.array([x, y])


def tilt_xml():
    grid = "\n".join(
        f'      <geom class="trim" type="cylinder" size=".0013 .0003" pos="{i * 0.03} {j * 0.03} 0" material="steel"/>'
        for i in range(-7, 8)
        for j in range(-4, 5)
        if i < 6 or j > -3
    )
    return auxiliary(
        "tilt",
        f"""
    <camera name="overview" pos=".37 -.63 .62" xyaxes=".862 .506 0 -.327 .56 .76" fovy="35"/>
    <camera name="top" pos="0 0 .86" fovy="34"/>
    <geom class="trim" pos="0 0 -.136" size=".32 .193 .014" material="base"/>
    <geom class="trim" pos="0 0 -.116" size=".313 .186 .007" material="steel"/>
    <geom class="trim" pos="0 0 -.108" size=".305 .18 .003" material="graphite"/>
    <geom class="trim" pos="-.287 0 -.063" size=".018 .05 .054" material="base"/>
    <geom class="trim" pos=".287 0 -.063" size=".018 .05 .054" material="base"/>
    <body name="board">
      <joint name="roll" type="hinge" axis="1 0 0" damping=".14" armature=".01" range="-.26 .26"/>
      <joint name="pitch" type="hinge" axis="0 1 0" damping=".14" armature=".01" range="-.26 .26"/>
      <geom pos="0 0 -.009" size=".254 .171 .009" mass=".75" material="graphite"/>
      <geom class="trim" pos="0 0 -.02" size=".254 .171 .002" material="cobalt"/>
{grid}
      <geom size=".254 .006 .017" pos="0 -.165 .017" material="steel"/>
      <geom size=".254 .006 .017" pos="0 .165 .017" material="steel"/>
      <geom size=".006 .159 .017" pos="-.248 0 .017" material="steel"/>
      <geom size=".006 .159 .017" pos=".248 0 .017" material="steel"/>
      <geom size=".19 .006 .021" pos="-.052 .053 .021" material="enamel"/>
      <geom size=".19 .006 .021" pos=".052 -.053 .021" material="enamel"/>
      <geom class="trim" pos=".112 .053 .042" size=".024 .006 .0006" material="cobalt"/>
      <geom class="trim" pos="-.112 -.053 .042" size=".024 .006 .0006" material="cobalt"/>
      <geom class="trim" type="cylinder" size=".032 .0003" pos="-.206 .112 .0005" material="cobalt"/>
      <geom class="trim" pos=".207 -.124 .0005" size=".035 .035 .0004" material="green"/>
      <geom class="trim" pos=".207 -.124 .001" size=".031 .031 .0004" material="base"/>
      <site name="goal" pos="{BAY[0]} {BAY[1]} .0015" size=".006" rgba=".08 .95 .62 1"/>
      <camera name="board" pos="0 -.395 .38" xyaxes="1 0 0 0 .69 .72" fovy="43"/>
    </body>
    <body name="marble" pos="-.206 .112 .023">
      <freejoint name="ball"/>
      <geom type="sphere" size=".023" mass=".044" material="orange" condim="6"
            friction=".62 .001 .00019" solref=".006 1"/>
    </body>""",
        """    <position name="roll" joint="roll" kp="27" kv="1.6" ctrlrange="-.25 .25"/>
    <position name="pitch" joint="pitch" kp="32" kv="2.1" ctrlrange="-.25 .25"/>""",
    )


def relay_path(t):
    phase = min(1, max(0, (t - 0.075) / 0.13))
    back = min(1, max(0, (t - 0.25) / 0.18))
    return np.array([0.047 * (math.cos(math.pi * back) - math.cos(math.pi * phase))])


def relay_xml():
    dominoes = []
    for i in range(PIECES):
        t = i / (PIECES - 1)
        x, y = t * 0.9 - 0.45, -0.084 * math.cos(2 * math.pi * t)
        a = math.atan2(0.084 * 2 * math.pi * math.sin(2 * math.pi * t), 0.9)
        color = f".065 {0.33 + 0.49 * t} {0.975 - 0.28 * t} 1"
        if i == PIECES - 1:
            color = "1 .38 .045 1"
        dominoes.append(f"""
    <geom class="trim" size=".006 .043 .0003" pos="{x} {y} 0" euler="0 0 {a}" material="steel"/>
    <body name="tile{i}" pos="{x} {y} .0522" euler="0 0 {a}">
      <freejoint/>
      <geom size=".008 .025 .052" mass=".069" rgba="{color}" solref=".006 1"/>
      <geom class="trim" size=".0082 .0252 .0016" pos="0 0 .037" material="enamel"/>
    </body>""")
    return auxiliary(
        "relay",
        f"""
    <camera name="overview" pos=".33 -1.19 .65" xyaxes=".956 .293 0 -.14 .44 .89" fovy="39"/>
    <camera name="top" pos="-.04 0 1.38" fovy="39"/>
    <camera name="finish" pos=".653 -.235 .16" xyaxes=".5 .866 0 -.29 .17 .94" fovy="44"/>
    <geom class="trim" pos="-.04 0 -.037" size=".66 .27 .02" material="base"/>
    <geom name="deck" size=".65 .26 .009" pos="-.04 0 -.009" material="graphite"/>
    <geom class="trim" size=".65 .001 .0003" pos="-.04 .223 0" material="steel"/>
    <geom class="trim" size=".65 .001 .0003" pos="-.04 -.223 0" material="steel"/>
    <geom class="trim" pos="-.599 -.084 .035" size=".063 .043 .035" material="base"/>
    <geom class="trim" pos="-.599 -.084 .071" size=".049 .035 .002" material="steel"/>
    <geom class="trim" pos=".542 -.084 .0003" size=".049 .048 .0003" material="green"/>
    <geom class="trim" pos=".542 -.084 .0008" size=".046 .045 .0003" material="base"/>
    <body name="striker" pos="-.515 -.084 .064">
      <joint name="stroke" type="slide" axis="1 0 0" range="0 .1" damping=".8"/>
      <geom class="trim" type="cylinder" fromto="-.122 0 0 0 0 0" size=".011" material="steel"/>
      <geom size=".01 .021 .023" mass=".14" material="orange"/>
    </body>
{"".join(dominoes)}""",
        """    <position name="stroke" joint="stroke" kp="370" kv="13" ctrlrange="0 .1"/>""",
    )
