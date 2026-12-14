"""Adult-size humanoid (1.75 m, 78 kg) written as MuJoCo XML text.

Every number is in the tables below, so the body changes by editing numbers.

Sources (see DESIGN.md for links)
  [W] Winter, Biomechanics of Human Movement: segment mass fractions and
      lengths as a share of body mass / height (Dempster cadaver data).
  [R] Range-of-motion norms (CDC Joint ROM Study, AAOS-style tables), degrees.
  [T] Peak isokinetic torque per kg (hip ext ~2.55, hip flex ~2.3, knee ext
      ~2.7, knee flex ~1.7 N*m/kg) x BODY_MASS. Other torques are estimates.

Joint sign rule: left-side ranges are written once; for the right side,
rotations about x and z are mirrored (range flipped).
"""
import math
from dataclasses import dataclass

from humanoid_football.body_mesh import BLACK, RED, SKIN, WHITE, geoms_xml

AXIS_VECTOR = {"x": "1 0 0", "y": "0 1 0", "z": "0 0 1"}

BODY_HEIGHT, BODY_MASS = 1.75, 78.0

# segment mass as share of body mass [W]
FRACTION = {"pelvis": 0.142, "torso": 0.355, "neck": 0.011, "head": 0.070,
            "upper_arm": 0.028, "forearm": 0.016, "hand": 0.006,
            "thigh": 0.100, "shank": 0.0465, "foot": 0.0125, "toe": 0.002}


def mass(segment):
    """Mass in kg of one body segment."""
    return round(FRACTION[segment] * BODY_MASS, 3)


# lengths (metres) [W] for a 1.75 m person
HIP_Y, HIP_Z = 0.09, 0.0       # hip joint sideways offset from pelvis centre
WAIST_Z = 0.10                 # waist above pelvis centre
SHOULDER = (0.0, 0.20, 0.38)   # relative to waist
NECK_Z = 0.44                  # relative to waist
THIGH, SHANK = 0.43, 0.43      # 0.245 H, 0.246 H
UPPER_ARM, FOREARM, HAND = 0.326, 0.255, 0.19   # 0.186 H, 0.146 H, 0.108 H
ANKLE_HEIGHT = 0.08
PELVIS_START_Z = ANKLE_HEIGHT + SHANK + THIGH + 0.005


def deg(angle):
    return math.radians(angle)


@dataclass(frozen=True)
class JointSpec:
    """One hinge joint with its motor. Range is the left-side range (rad)."""
    name: str
    axis: str
    lo: float
    hi: float
    torque: float  # maximum motor torque, N*m

    def range_for(self, side):
        if side == -1 and self.axis in ("x", "z"):
            return (-self.hi, -self.lo)
        return (self.lo, self.hi)


def J(name, axis, lo_deg, hi_deg, torque):
    return JointSpec(name, axis, deg(lo_deg), deg(hi_deg), torque)


# trunk: lumbar+thoracic combined [R]: flex 60, ext 25, bend 30, twist 40
WAIST = (J("waist_z", "z", -40, 40, 70), J("waist_y", "y", -25, 60, 200),
         J("waist_x", "x", -30, 30, 120))
# neck [R]: flex 50, ext 60, turn 80, tilt 40
NECK = (J("neck_z", "z", -80, 80, 30), J("neck_y", "y", -60, 50, 30),
        J("neck_x", "x", -40, 40, 30))
# shoulder [R]: flex 180, ext 60, abd 180, add 30, rotation int 70 / ext 90
SHOULDER_J = (J("shoulder_y", "y", -180, 60, 60),
              J("shoulder_x", "x", -30, 180, 60),
              J("shoulder_z", "z", -70, 90, 30))
ELBOW = (J("elbow_y", "y", -150, 0, 70),)            # [R] 0-150
FOREARM_J = (J("forearm_z", "z", -80, 80, 10),)      # [R] pronate/supinate 80
WRIST = (J("wrist_y", "y", -70, 80, 12),             # [R] ext 70, flex 80
         J("wrist_x", "x", -30, 20, 12))             # [R] ulnar 30, radial 20
# hip [R]: flex 120, ext 20, abd 45, add 30, rotate 45  |  torque [T]
HIP = (J("hip_y", "y", -120, 20, 200),
       J("hip_x", "x", -30, 45, 115),
       J("hip_z", "z", -45, 45, 60))
KNEE = (J("knee_y", "y", 0, 140, 210),)              # [R] 0-140  [T]
# ankle [R]: dorsiflex 20, plantarflex 50, invert 35, evert 15
ANKLE = (J("ankle_y", "y", -20, 50, 150),
         J("ankle_x", "x", -35, 15, 40))
TOE = (J("toe_y", "y", -70, 45, 25),)                # [R] toe ext 70, flex 45


class RobotBuilder:
    """Builds the body XML and the matching motor (actuator) XML."""

    def __init__(self):
        self.actuators = []

    def joints(self, specs, side=None):
        """XML for a group of hinge joints; also records their motors."""
        out = []
        for spec in specs:
            name = spec.name + (f"_{'l' if side == 1 else 'r'}" if side else "")
            lo, hi = spec.range_for(side or 1)
            out.append(f'<joint name="{name}" axis="{AXIS_VECTOR[spec.axis]}" '
                       f'range="{lo} {hi}"/>')
            kp = 2.5 * spec.torque
            self.actuators.append(
                f'<position name="{name}" joint="{name}" kp="{kp}" '
                f'kv="{0.1 * kp}" ctrlrange="{lo} {hi}" '
                f'forcerange="{-spec.torque} {spec.torque}"/>')
        return "\n".join(out)

    def leg(self, side):
        s, tag = side, ("l" if side == 1 else "r")
        return f"""
<body name="thigh_{tag}" pos="0 {s * HIP_Y} {HIP_Z}">
  {self.joints(HIP, s)}
  <geom name="thigh_{tag}" type="capsule" fromto="0 0 0 0 0 {-THIGH}" size="0.065" mass="{mass('thigh')}" rgba="{WHITE}"/>
  {geoms_xml("thigh", tag)}
  <body name="shank_{tag}" pos="0 0 {-THIGH}">
    {self.joints(KNEE, s)}
    <geom name="shank_{tag}" type="capsule" fromto="0 0 0 0 0 {-SHANK}" size="0.05" mass="{mass('shank')}" rgba="{WHITE}"/>
  {geoms_xml("shank", tag)}
    <body name="foot_{tag}" pos="0 0 {-SHANK}">
      {self.joints(ANKLE, s)}
      <geom name="foot_{tag}" type="box" pos="0.035 0 -0.045" size="0.095 0.045 0.035" mass="{mass('foot')}" friction="1.2 0.01 0.001" rgba="{BLACK}"/>
  {geoms_xml("foot", tag)}
      <body name="toe_{tag}" pos="0.13 0 -0.05">
        {self.joints(TOE, s)}
        <geom name="toe_{tag}" type="box" pos="0.035 0 0" size="0.035 0.045 0.03" mass="{mass('toe')}" friction="1.2 0.01 0.001" rgba="{BLACK}"/>
  {geoms_xml("toe", tag)}
      </body>
    </body>
  </body>
</body>"""

    def arm(self, side):
        s, tag = side, ("l" if side == 1 else "r")
        x, y, z = SHOULDER
        return f"""
<body name="upper_arm_{tag}" pos="{x} {s * y} {z}">
  {self.joints(SHOULDER_J, s)}
  <geom name="upper_arm_{tag}" type="capsule" fromto="0 0 0 0 0 {-UPPER_ARM}" size="0.05" mass="{mass('upper_arm')}" rgba="{RED}"/>
  {geoms_xml("upper_arm", tag)}
  <body name="forearm_{tag}" pos="0 0 {-UPPER_ARM}">
    {self.joints(ELBOW + FOREARM_J, s)}
    <geom name="forearm_{tag}" type="capsule" fromto="0 0 0 0 0 {-FOREARM}" size="0.04" mass="{mass('forearm')}" rgba="{SKIN}"/>
  {geoms_xml("forearm", tag)}
    <body name="hand_{tag}" pos="0 0 {-FOREARM}">
      {self.joints(WRIST, s)}
      <geom name="hand_{tag}" type="box" pos="0 0 {-HAND / 2}" size="0.02 0.045 {HAND / 2}" mass="{mass('hand')}" rgba="{SKIN}"/>
  {geoms_xml("hand", tag)}
    </body>
  </body>
</body>"""

    def head(self):
        return f"""
<body name="head" pos="0 0 {NECK_Z}">
  {self.joints(NECK)}
  <geom name="neck" type="capsule" fromto="0 0 0 0 0 0.07" size="0.045" mass="{mass('neck')}" rgba="{SKIN}"/>
  <geom name="head" type="sphere" pos="0 0 0.16" size="0.105" mass="{mass('head')}" rgba="{SKIN}"/>
  {geoms_xml("head")}
</body>"""

    def torso(self):
        return f"""
<body name="torso" pos="0 0 {WAIST_Z}">
  {self.joints(WAIST)}
  <geom name="torso" type="ellipsoid" pos="0 0 0.22" size="0.10 0.17 0.27" mass="{mass('torso')}" rgba="{RED}"/>
  {geoms_xml("torso")}
  {self.head()}
  {self.arm(1)}
  {self.arm(-1)}
</body>"""

    def body_xml(self):
        """The whole robot, starting at the pelvis."""
        return f"""
<body name="pelvis" pos="0 0 {PELVIS_START_Z}" childclass="robot">
  <freejoint name="root"/>
  <geom name="pelvis" type="ellipsoid" pos="0 0 0.03" size="0.09 0.16 0.10" mass="{mass('pelvis')}" rgba="{WHITE}"/>
  {geoms_xml("pelvis")}
  {self.torso()}
  {self.leg(1)}
  {self.leg(-1)}
</body>"""


def build_robot():
    """Return (body_xml, actuator_xml)."""
    builder = RobotBuilder()
    body = builder.body_xml()
    return body, "\n".join(builder.actuators)
