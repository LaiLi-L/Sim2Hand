"""Reference feedback policies and physical success checks for five MuJoCo tasks."""

from math import atan, atan2, cos, sin, pi

import numpy as np

from ..tasks import FEEDBACK_HZ as HZ, FEEDBACK_STEPS
from .models import engine
from .puzzles import auxiliary

RADIUS = 0.141
TORQUE = 0.06


def flywheel_policy(q, v, t):
    """Swing up with motor torque and damp the residual wheel speed upright."""
    angle, speed = q[0], v[0]
    error = angle % (2 * pi) - pi
    if abs(error) < 0.45 and abs(speed) < 5.5:
        torque = 0.68 * error + 0.083 * speed + 0.00044 * v[1]
    elif t == 0:
        torque = -TORQUE
    else:
        # Approximate energy deficit of the link and wheel about the free pivot.
        deficit = 0.275 * (1 + cos(angle)) - 0.0047 * speed**2 / 2
        torque = -1.35 * speed * deficit
    return [np.clip(torque, -TORQUE, TORQUE)]


def reference(t):
    """Position, velocity and acceleration along a circle with a smooth start and stop."""
    duration = FEEDBACK_STEPS / HZ - 0.5
    phase = min(t / duration, 1)
    theta = 2 * pi * phase**2 * (3 - 2 * phase)
    omega = 12 * pi * phase * (1 - phase) / duration
    alpha = 12 * pi * (1 - 2 * phase) / duration**2 if phase < 1 else 0
    radial = RADIUS * np.array([cos(theta), sin(theta)])
    tangent = np.array([-radial[1], radial[0]])
    return radial, omega * tangent, alpha * tangent - omega**2 * radial


def orbit_policy(q, v, t):
    """A rolling sphere accelerates at roughly 5/7 of gravity along the slope."""
    xy, velocity, accel = reference(t)
    correction = 32 * (xy - q[2:4]) + 9 * (velocity - v[2:4])
    pitch, minus_roll = np.clip((accel + correction) * 7 / (5 * 9.81), -0.22, 0.22)
    return [-minus_roll, pitch]


def yaw(q):
    w, x, y, z = q[3:7]
    return atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def slalom_policy(q, v, t):
    """Follow the dotted path using curvature, heading and cross-track error."""
    k = pi / 0.52  # one half-wave per 52 cm between posts
    a = k * min(q[0], 0.78)
    c = cos(a)
    y = -0.204 * c * abs(c)
    slope = 0.408 * k * abs(c) * sin(a)
    curvature = 0.408 * k**2 * np.sign(c) * cos(2 * a) / (1 + slope**2) ** 1.5
    speed = max(0, min(0.48, t * 3, 7 * (0.78 - q[0])))
    turn = speed * curvature + 11 * (atan(slope) - yaw(q)) + 42 * (y - q[1])
    if q[0] > 0.769:
        turn = -10 * yaw(q)
    # Half-track 72 mm, wheel radius 45 mm. The velocity drives take rad/s.
    wheels = np.array([speed - 0.072 * turn, speed + 0.072 * turn])
    return np.clip(wheels / 0.045, -26, 26)


def smooth(s):
    """Quintic transition with zero speed and acceleration at each end."""
    s = min(max(s, 0.0), 1.0)
    return s**3 * (10 + s * (-15 + 6 * s))


def flight_reference(t):
    x = 1.68 * smooth((t - 0.92) / 3.05) - 0.84
    wave = sin(pi * x / 0.84)
    z = 0.04 + 0.485 * smooth(t / 0.95) - 0.486 * smooth((t - 3.96) / 0.88)
    return np.array([x, -0.16 * wave, z + 0.1 * wave])


def flight_policy(q, v, t):
    """Position feedback sets a thrust direction. Attitude feedback mixes four forces."""
    if t > 4.4 and q[2] < 0.046:
        return np.zeros(4)  # motors off for touchdown
    dt = 1 / HZ
    goal = flight_reference(t)
    past, future = flight_reference(t - dt), flight_reference(t + dt)
    vel = (future - past) / (2 * dt)
    acc = (future + past - 2 * goal) / dt**2
    acc += [0, 0, 9.81] + 17 * (goal - q[:3]) + 7 * (vel - v[:3])
    rot = np.empty(9)
    engine().mju_quat2Mat(rot, q[3:7])
    local = rot.reshape(3, 3).T @ acc
    up = local / max(np.linalg.norm(local), 1e-9)
    error = np.array([-up[1], up[0], -yaw(q)])
    inertia = np.array([0.00029, 0.00029, 0.00049])
    roll, pitch, spin = inertia * (320 * error - 28 * v[3:])
    lift = 0.126 * local[2]
    x, y, z = roll / 0.064, pitch / 0.064, spin / 0.012
    forces = (
        np.array(
            [lift + x - y + z, lift - x - y - z, lift + x + y - z, lift - x + y + z]
        )
        / 4
    )
    return np.clip(forces, 0, 0.9)


def crane_policy(q, v, t):
    """Shift the trolley to damp the swing of the unpowered suspension."""
    height = 0.222 * (smooth(t / 0.74) - smooth((t - 3.94) / 0.85))
    duration = 2.4
    s = np.clip((t - 0.78) / duration, 0, 1)
    speed = 30 * s**2 * (1 - s) ** 2 / duration
    acc = 60 * s * (1 - s) * (1 - 2 * s) / duration**2
    angle = -acc / 9.81  # small-angle load deflection
    travel = smooth(s) + speed * 33 / 310 - 0.347 * angle
    travel -= 0.085 * (q[2] - angle) + 0.024 * v[2]
    return [np.clip(travel, -0.02, 1.02), height + 0.0025]


def flywheel_xml():
    ticks = []
    for i in range(60):
        a = i * pi / 30
        size = 0.011 if i % 5 == 0 else 0.004
        color = "green" if i in (59, 0, 1) else "steel"
        ticks.append(
            f'    <geom class="trim" pos="{0.246 * sin(a)} .045 {0.235 + 0.246 * cos(a)}" '
            f'euler="0 {a} 0" size=".0013 .001 {size}" material="{color}"/>'
        )
    return auxiliary(
        "reaction wheel",
        f"""
    <camera name="overview" pos=".498 -.945 .49" xyaxes=".883 .469 0 -.107 .2 .974" fovy="34"/>
    <camera name="face" pos="0 -1.02 .235" xyaxes="1 0 0 0 0 1" fovy="30"/>
    <geom class="trim" pos="0 .044 -.064" size=".292 .156 .023" material="base"/>
    <geom class="trim" pos="0 .044 -.041" size=".278 .142 .006" material="steel"/>
    <geom class="trim" pos="0 .044 -.033" size=".274 .138 .006" material="graphite"/>
    <geom class="trim" type="cylinder" pos="0 .077 .235" euler="1.5708 0 0" size=".267 .026" material="steel"/>
    <geom class="trim" type="cylinder" pos="0 .048 .235" euler="1.5708 0 0" size=".261 .003" material="base"/>
    <geom class="trim" type="cylinder" pos="0 .044 .235" euler="1.5708 0 0" size=".231 .001" material="graphite"/>
    <geom class="trim" type="cylinder" pos="0 .022 .235" euler="1.5708 0 0" size=".039 .025" material="steel"/>
{chr(10).join(ticks)}
    <body name="pendulum" pos="0 0 .235">
      <joint name="pivot" type="hinge" axis="0 -1 0" damping=".0004"/>
      <geom class="trim" type="capsule" fromto="0 0 0 0 0 -.166" size=".015" mass=".05" material="enamel"/>
      <geom class="trim" pos="0 -.014 -.078" size=".004 .002 .076" material="cobalt"/>
      <geom class="trim" type="cylinder" pos="0 -.012 0" euler="1.5708 0 0" size=".029 .01" material="cobalt"/>
      <geom class="trim" type="cylinder" pos="0 -.022 0" euler="1.5708 0 0" size=".013 .003" material="steel"/>
      <body name="wheel" pos="0 -.025 -.166">
        <joint name="spin" type="hinge" axis="0 -1 0" damping=".00001"/>
        <geom class="trim" type="cylinder" size=".068 .01" euler="1.570796 0 0" mass=".144" material="orange"/>
        <geom class="trim" type="cylinder" size=".053 .001" pos="0 -.010 0" euler="1.5708 0 0" material="base"/>
        <geom class="trim" pos="0 -.012 -.033" size=".006 .001 .034" material="enamel"/>
        <geom class="trim" type="cylinder" size=".019 .003" pos="0 -.013 0" euler="1.5708 0 0" material="steel"/>
        <geom class="trim" type="cylinder" size=".012 .004" pos="0 -.014 0" euler="1.5708 0 0" material="base"/>
      </body>
    </body>""",
        f'    <motor name="torque" joint="spin" ctrlrange="{-TORQUE} {TORQUE}"/>',
    )


def orbit_xml():
    marks = []
    for i in range(48):
        a = i * pi / 24
        size = 0.012 if i % 6 == 0 else 0.0045
        color = "green" if i % 12 == 0 else "steel"
        marks.append(
            f'      <geom class="trim" pos="{0.203 * cos(a)} {0.203 * sin(a)} .0004" '
            f'euler="0 0 {a}" size="{size} .0016 .0006" material="{color}"/>'
        )
    return auxiliary(
        "orbit",
        f"""
    <camera name="overview" pos=".418 -.56 .566" xyaxes=".803 .596 0 -.37 .496 .787" fovy="34"/>
    <geom class="trim" type="cylinder" pos="0 0 -.131" size=".255 .014" material="base"/>
    <geom class="trim" type="cylinder" pos="0 0 -.115" size=".242 .005" material="steel"/>
    <geom class="trim" type="cylinder" pos="0 0 -.099" size=".228 .014" material="graphite"/>
    <geom class="trim" type="cylinder" pos="0 0 -.065" size=".12 .035" material="base"/>
    <geom class="trim" type="sphere" pos="0 0 -.042" size=".032" material="steel"/>
    <body name="platform">
      <camera name="board" pos="0 0 .85" fovy="34"/>
      <joint name="roll" type="hinge" axis="1 0 0" damping=".14" armature=".009" range="-.24 .24"/>
      <joint name="pitch" type="hinge" axis="0 1 0" damping=".14" armature=".009" range="-.24 .24"/>
      <geom type="cylinder" pos="0 0 -.013" size=".233 .013" mass=".76" material="graphite"/>
      <geom class="trim" type="cylinder" pos="0 0 -.019" size=".234 .004" material="cobalt"/>
      <geom class="trim" type="cylinder" pos="0 0 0" size=".151 .0003" material="green"/>
      <geom class="trim" type="cylinder" pos="0 0 .0003" size=".131 .0003" material="graphite"/>
      <geom class="trim" type="cylinder" pos="0 0 .0006" size=".086 .0003" material="base"/>
      <geom class="trim" pos="0 0 .001" size=".012 .001 .0003" material="steel"/>
      <geom class="trim" pos="0 0 .001" size=".001 .012 .0003" material="steel"/>
{chr(10).join(marks)}
    </body>
    <body name="ball" pos="{RADIUS} 0 .026">
      <freejoint name="ball"/>
      <geom type="sphere" size=".026" mass=".048" material="orange" friction=".60 .002 .0001" solref=".005 1"/>
    </body>""",
        """    <position name="roll" joint="roll" kp="78" kv="2.0" ctrlrange="-.22 .22"/>
    <position name="pitch" joint="pitch" kp="78" kv="2.0" ctrlrange="-.22 .22"/>""",
    )


POLICIES = {
    "flywheel": flywheel_policy,
    "orbit": orbit_policy,
    "slalom": slalom_policy,
    "flight": flight_policy,
    "crane": crane_policy,
}


class Trial:
    """Collect measured states and contacts, including impacts between samples."""

    def __init__(self, task, model, data):
        self.task, self.model, self.data = task, model, data
        self.positions = []
        # The three MJCF files mark physical obstacles with geom group 2.
        self.obstacles = model.geom_group == 2
        self.check_contacts = bool(self.obstacles.any())
        self.collision = False

    def advance(self, stride):
        mj = engine()
        if self.check_contacts:
            for _ in range(stride):
                mj.mj_step(self.model, self.data)
                self.collision |= bool(self.obstacles[self.data.contact.geom].any())
        else:
            mj.mj_step(self.model, self.data, nstep=stride)
        self.positions.append(self.data.qpos.copy())

    def score(self):
        result = metrics(self.task, np.asarray(self.positions))
        if self.check_contacts:
            result["obstacle_contact"] = self.collision
            result["reached"] &= not self.collision
        return result


def metrics(task, positions):
    last = positions[-1]
    if task == "slalom":
        posts = np.array([-0.52, 0, 0.52])
        crossing = positions[np.argmin(abs(positions[:, :1] - posts), axis=0)]
        sides = crossing[:, 1] * [1, -1, 1]
        count = int(np.sum((abs(crossing[:, 0] - posts) < 0.02) & (sides > 0.15)))
        miss = float(np.linalg.norm(last[:2] - [0.78, 0]))
        heading = float(np.degrees(abs(yaw(last))))
        return dict(
            posts_passed=count,
            parking_error_m=miss,
            heading_error_deg=heading,
            reached=count == 3 and miss < 0.02 and heading < 5,
        )
    if task == "flight":
        hoops = np.array([[-0.42, 0.16, 0.425], [0.42, -0.16, 0.625]])
        crossing = positions[np.argmin(abs(positions[:, :1] - hoops[:, 0]), axis=0)]
        offset = np.linalg.norm(crossing[:, 1:3] - hoops[:, 1:], axis=1)
        count = int(
            np.sum((abs(crossing[:, 0] - hoops[:, 0]) < 0.02) & (offset < 0.07))
        )
        miss = float(np.linalg.norm(last[:2] - [0.84, 0]))
        settled = bool(np.all(abs(positions[-5:, 2] - 0.04) < 0.001))
        return dict(
            hoops_passed=count,
            landing_error_m=miss,
            settled=settled,
            reached=count == 2 and miss < 0.02 and settled,
        )
    if task == "crane":
        miss = abs(float(last[0] + 0.347 * sin(last[2]) - 1))
        sway = float(np.degrees(abs(positions[-20:, 2])).max())
        placed = bool(abs(last[1] + 0.002) < 0.003)
        return dict(
            placement_error_m=miss,
            final_sway_deg=sway,
            reached=miss < 0.01 and sway < 1 and placed,
        )
    if task == "flywheel":
        tail = positions[-HZ:, 0] % (2 * pi) - pi
        peak = float(np.degrees(np.abs(tail).max()))
        return dict(final_second_peak_deg=peak, reached=len(tail) == HZ and peak < 1)
    xy = positions[:, 2:4]
    goal = [reference((k + 1) / HZ)[0] for k in range(len(xy))]
    error = float(np.linalg.norm(xy - goal, axis=1).max())
    turns = float(np.unwrap(np.arctan2(xy[:, 1], xy[:, 0]))[-1] / (2 * pi))
    return dict(
        max_tracking_error_m=error,
        turns=turns,
        reached=error < 0.025 and abs(turns - 1) < 0.02,
    )
