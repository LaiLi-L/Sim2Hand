"""Two workcells with unactuated parts and editable joint targets."""

import math

import numpy as np

from .puzzles import auxiliary

SOCKET = np.array([0.154, 0.0, 0.056])


def _ease(t, start, end):
    a = max(0, min(1, (t - start) / (end - start)))
    return a * a * (3 - 2 * a)


def insert_path(t):
    travel = _ease(t, 0.38, 0.68)
    turn = _ease(t, 0.41, 0.65)
    close = _ease(t, 0.17, 0.24) - _ease(t, 0.82, 0.865)
    down = (
        _ease(t, 0.00, 0.15)
        - _ease(t, 0.26, 0.40)
        + _ease(t, 0.68, 0.81)
        - _ease(t, 0.885, 0.99)
    )
    return np.array(
        [0.308 * travel, 0.111 * down, math.pi / 2 * turn, 0.023 * close, 0.023 * close]
    )


def insert_xml():
    supports = []
    jaws = []
    for side in (-1, 1):
        x = side * 0.305
        supports.append(f"""
    <geom class="trim" pos="{x} .071 .143" size=".021 .025 .171" material="enamel"/>
    <geom class="trim" pos="{x} .045 .143" size=".012 .003 .15" material="steel"/>
    <geom class="trim" pos="{x} .071 .009" size=".032 .036 .027" material="base"/>
    <geom class="trim" pos="{x} .071 .026" size=".033 .037 .004" material="cobalt"/>
    <geom class="trim" pos="{x} .071 .299" size=".029 .031 .032" material="base"/>
    <geom class="trim" type="cylinder" pos="{x} .038 .299" euler="1.5708 0 0" size=".013 .004" material="steel"/>
    <geom pos="{SOCKET[0] + side * 0.058} 0 .028" size=".037 .107 .028" material="steel"/>
    <geom pos=".154 {side * 0.079} .028" size=".021 .027 .028" material="steel"/>
    <geom class="trim" pos="{SOCKET[0] + side * 0.025} 0 .056" size=".004 .060 .0006" material="green"/>
    <geom class="trim" pos=".154 {side * 0.056} .056" size=".021 .004 .0006" material="green"/>
    <geom class="trim" pos="-.154 {side * 0.047} .0001" size=".069 .002 .0003" material="orange"/>""")
        for sign in (-1, 1):
            supports.append(
                f'    <geom class="trim" type="cylinder" size=".008 .001" '
                f'pos="{0.154 + side * 0.078} {sign * 0.09} .056" material="graphite"/>'
            )
        name = "far" if side == 1 else "near"
        jaws.append(f"""
          <body name="{name}" pos="0 {side * 0.054} -.033">
            <joint type="slide" name="{name}" axis="0 {-side} 0" range="0 .026" damping=".5"/>
            <geom class="trim" pos="0 0 -.025" size=".019 .007 .029" material="steel"/>
            <geom class="trim" pos="0 0 -.008" size=".021 .009 .008" material="cobalt"/>
            <geom name="{name}_pad" pos="0 {-side * 0.007} -.047" size=".019 .003 .017"
                  mass=".032" material="base" friction="2 .008 .0005" condim="4" solref=".004 1"/>
          </body>""")
    return auxiliary(
        "insert",
        f"""
    <camera name="overview" pos=".465 -.885 .552" xyaxes=".885 .465 0 -.173 .33 .93" fovy="32"/>
    <camera name="top" pos="0 -.2 1.05" xyaxes="1 0 0 0 .975 .222" fovy="35"/>
    <geom pos="0 0 -.025" size=".36 .185 .025" material="graphite"/>
    <geom class="trim" pos="0 0 -.054" size=".363 .188 .009" material="base"/>
    <geom class="trim" pos="0 0 -.045" size=".361 .186 .002" material="cobalt"/>
    <geom class="trim" pos="-.154 0 .0001" size=".095 .107 .0002" material="base"/>
    <geom class="trim" pos="0 .078 .302" size=".305 .015 .023" material="steel"/>
    <geom class="trim" pos="0 .062 .302" size=".305 .002 .008" material="base"/>
    <geom class="trim" pos="0 .075 .271" size=".28 .005 .005" material="steel"/>
{chr(10).join(supports)}
    <body name="carriage" pos="-.154 0 .302">
      <joint type="slide" name="x" axis="1 0 0" range="-.10 .408" damping="1.0"/>
      <geom class="trim" pos="0 .023 0" size=".045 .043 .033" material="enamel" mass=".16"/>
      <geom class="trim" pos="0 -.022 0" size=".034 .004 .02" material="base"/>
      <geom class="trim" pos="-.013 -.027 0" size=".013 .002 .003" material="green"/>
      <body name="press" pos="0 0 -.031" gravcomp="1">
        <joint name="z" type="slide" axis="0 0 -1" range="-.006 .123" damping="1"/>
        <geom class="trim" type="cylinder" size=".015 .087" pos="0 0 .073" material="steel" mass=".10"/>
        <camera name="wrist" pos=".088 -.172 .012" xyaxes=".89 .456 0 -.239 .467 .851" fovy="51"/>
        <body name="grip" gravcomp="1">
          <joint name="yaw" type="hinge" axis="0 0 1" range="-.1 1.65" armature=".001"/>
          <geom class="trim" type="cylinder" size=".034 .014" material="base" mass=".095"/>
          <geom class="trim" type="cylinder" size=".0342 .004" pos="0 0 -.006" material="cobalt"/>
          <geom class="trim" pos="0 0 -.024" size=".023 .068 .01" material="enamel" mass=".032"/>
{chr(10).join(jaws)}
        </body>
      </body>
    </body>
    <body name="key" pos="-.154 0 .056">
      <freejoint name="key"/>
      <geom pos="0 0 -.028" size=".047 .016 .028" mass=".024" material="orange" solref=".004 1"/>
      <geom pos="0 0 .023" size=".056 .029 .023" mass=".031" material="orange" solref=".004 1"/>
      <geom class="trim" pos="0 0 .046" size=".029 .006 .0005" material="enamel"/>
      <geom class="trim" pos=".04 0 .046" type="cylinder" size=".007 .0006" material="enamel"/>
    </body>""",
        """
    <position name="x" joint="x" kp="3200" kv="66" ctrlrange="-.10 .408"/>
    <position name="z" joint="z" kp="3500" kv="66" ctrlrange="0 .12"/>
    <position name="yaw" joint="yaw" kp="17" kv=".37" ctrlrange="0 1.60"/>
    <position name="far" joint="far" kp="850" kv="10" ctrlrange="0 .026"/>
    <position name="near" joint="near" kp="850" kv="10" ctrlrange="0 .026"/>""",
    )


POCKET = 0.099


def catch_path(t):
    slide = (
        -0.105 * _ease(t, 0.015, 0.21)
        + 0.21 * _ease(t, 0.26, 0.50)
        - 0.105 * _ease(t, 0.55, 0.78)
    )
    gates = [
        0.065 * _ease(t, release, release + 0.035) for release in (0.045, 0.62, 0.33)
    ]
    return np.array([slide, *gates])


def catch_xml():
    angle = 0.258
    rails, trays, balls, gates, motors = [], [], [], [], []
    for i, color in enumerate(["orange", "green", "cobalt"]):
        x = (i - 1) * 0.204
        y = 0.198
        z = 0.168 + (y - 0.101) * math.tan(angle)
        rails.append(f"""
    <body pos="{x} .101 .168" euler="{angle} 0 0">
      <geom pos="0 .018 -.012" size=".048 .177 .012" material="graphite" solref=".004 1"/>
      <geom class="trim" pos="0 .018 0" size=".009 .177 .0003" material="{color}"/>
      <geom pos=".052 .018 .011" size=".004 .177 .011" material="steel"/>
      <geom pos="-.052 .018 .011" size=".004 .177 .011" material="steel"/>
      <geom pos="0 .190 .014" size=".052 .005 .014" material="steel"/>
    </body>
    <geom class="trim" pos="{x} .205 .084" size=".049 .018 .09" material="base"/>
    <geom class="trim" pos="{x - 0.052} .198 .161" size=".006 .009 .127" material="base"/>
    <geom class="trim" pos="{x + 0.052} .198 .161" size=".006 .009 .127" material="base"/>
    <geom class="trim" pos="{x} -.026 .043" size=".045 .015 .052" material="steel"/>
    <geom class="trim" pos="{x} -.026 .075" size=".046 .016 .006" material="{color}"/>""")
        gates.append(f"""
    <body name="gate{i}" pos="{x} {y} {z + 0.025}">
      <joint type="slide" axis="0 0 1" name="gate{i}" range="0 .07" damping=".5"/>
      <geom size=".046 .007 .021" mass=".02" material="enamel" solref=".004 1"/>
    </body>""")
        balls.append(f"""
    <body name="ball{i}" pos="{x} {y + 0.035} {z + 0.035}">
      <freejoint name="ball{i}"/>
      <geom type="sphere" size=".024" mass=".058" material="{color}"
            friction=".36 .002 .0001" solref=".004 1" priority="1"/>
    </body>""")
        motors.append(
            f'    <position name="gate{i}" joint="gate{i}" kp="310" kv="5" ctrlrange="0 .07"/>'
        )
        trays.append(f"""
      <geom pos="{(i - 1) * POCKET} 0 -.007" size=".0495 .073 .007" material="graphite"/>
      <geom class="trim" pos="{(i - 1) * POCKET} -.074 .032" size=".047 .002 .005" material="{color}"/>
      <geom class="trim" pos="{(i - 1) * POCKET} 0 .0002" type="cylinder" size=".036 .0004" material="{color}"/>
      <geom class="trim" pos="{(i - 1) * POCKET} 0 .0006" type="cylinder" size=".03 .0004" material="base"/>""")
    sides = "\n".join(
        f'      <geom size=".004 .066 .0275" pos="{j * POCKET} 0 .0275" material="enamel"/>'
        for j in (-1.5, -0.5, 0.5, 1.5)
    )
    return auxiliary(
        "catch",
        f"""
    <camera name="overview" pos=".364 -.779 .605" xyaxes=".906 .423 0 -.225 .478 .849" fovy="36"/>
    <camera name="top" pos="0 .005 .978" fovy="35"/>
    <geom size=".333 .278 .024" pos="0 .012 -.033" material="graphite"/>
    <geom class="trim" size=".337 .283 .01" pos="0 .012 -.057" material="base"/>
    <geom class="trim" size=".33 .078 .002" pos="0 -.16 -.009" material="base"/>
    <geom class="trim" size=".31 .006 .009" pos="0 -.12 -.001" material="steel"/>
    <geom class="trim" size=".31 .006 .009" pos="0 -.20 -.001" material="steel"/>
{chr(10).join(rails)}
    <body name="tray" pos="0 -.16 .027">
      <joint type="slide" axis="1 0 0" name="tray" range="-.14 .14" damping="1"/>
      <camera name="basket" pos=".17 -.33 .365" xyaxes=".91 .415 0 -.252 .557 .792" fovy="46"/>
      <geom size=".152 .004 .0275" pos="0 .069 .0275" material="enamel"/>
      <geom size=".152 .004 .0275" pos="0 -.069 .0275" material="enamel"/>
      <geom class="trim" size=".154 .075 .006" pos="0 0 -.014" material="base"/>
{sides}
{chr(10).join(trays)}
    </body>
{chr(10).join(gates)}
{chr(10).join(balls)}""",
        f"""
    <position name="tray" joint="tray" kp="1250" kv="48" ctrlrange="-.14 .14"/>
{chr(10).join(motors)}""",
    )
