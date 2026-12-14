"""Adult-size humanoid (1.75 m, ~78 kg) written as MuJoCo XML text.

Every number (lengths, masses, joint limits, motor torque) is in the tables
below, so the body can be changed by editing numbers only.

Joint sign rule: left-side ranges are written once; for the right side,
rotations about x and z are mirrored (range flipped).
"""
from dataclasses import dataclass

AXIS_VECTOR = {"x": "1 0 0", "y": "0 1 0", "z": "0 0 1"}

# colours
RED, WHITE, SKIN, BLACK = ("0.85 0.1 0.1 1", "0.95 0.95 0.95 1",
                           "0.9 0.7 0.55 1", "0.1 0.1 0.1 1")

# lengths (metres)
HIP_Y, HIP_Z = 0.09, 0.0       # hip joint sideways offset from pelvis centre
WAIST_Z = 0.10                 # waist above pelvis centre
SHOULDER = (0.0, 0.20, 0.38)   # relative to waist
NECK_Z = 0.44                  # relative to waist
THIGH, SHANK = 0.43, 0.43
UPPER_ARM, FOREARM, HAND = 0.30, 0.27, 0.18
ANKLE_HEIGHT = 0.08
PELVIS_START_Z = ANKLE_HEIGHT + SHANK + THIGH + 0.005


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


WAIST = (JointSpec("waist_z", "z", -0.6, 0.6, 80),
         JointSpec("waist_y", "y", -0.5, 1.0, 150),
         JointSpec("waist_x", "x", -0.4, 0.4, 100))
NECK = (JointSpec("neck_z", "z", -1.0, 1.0, 20),
        JointSpec("neck_y", "y", -0.6, 0.8, 20),
        JointSpec("neck_x", "x", -0.4, 0.4, 20))
SHOULDER_J = (JointSpec("shoulder_y", "y", -3.0, 1.0, 60),
              JointSpec("shoulder_x", "x", -0.5, 3.0, 60),
              JointSpec("shoulder_z", "z", -1.5, 1.5, 40))
ELBOW = (JointSpec("elbow_y", "y", -2.5, 0.0, 50),)
WRIST = (JointSpec("wrist_y", "y", -1.0, 1.0, 15),
         JointSpec("wrist_x", "x", -0.7, 0.7, 15))
HIP = (JointSpec("hip_y", "y", -2.0, 0.5, 200),
       JointSpec("hip_x", "x", -0.5, 0.8, 150),
       JointSpec("hip_z", "z", -0.6, 0.6, 80))
KNEE = (JointSpec("knee_y", "y", 0.0, 2.4, 200),)
ANKLE = (JointSpec("ankle_y", "y", -0.5, 0.8, 120),
         JointSpec("ankle_x", "x", -0.35, 0.35, 50))
TOE = (JointSpec("toe_y", "y", -1.0, 0.3, 40),)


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
  <geom name="thigh_{tag}" type="capsule" fromto="0 0 0 0 0 {-THIGH}" size="0.065" mass="8" rgba="{WHITE}"/>
  <body name="shank_{tag}" pos="0 0 {-THIGH}">
    {self.joints(KNEE, s)}
    <geom name="shank_{tag}" type="capsule" fromto="0 0 0 0 0 {-SHANK}" size="0.05" mass="3.5" rgba="{WHITE}"/>
    <body name="foot_{tag}" pos="0 0 {-SHANK}">
      {self.joints(ANKLE, s)}
      <geom name="foot_{tag}" type="box" pos="0.035 0 -0.045" size="0.095 0.045 0.035" mass="1.1" friction="1.2 0.01 0.001" rgba="{BLACK}"/>
      <body name="toe_{tag}" pos="0.13 0 -0.05">
        {self.joints(TOE, s)}
        <geom name="toe_{tag}" type="box" pos="0.035 0 0" size="0.035 0.045 0.03" mass="0.2" friction="1.2 0.01 0.001" rgba="{BLACK}"/>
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
  <geom name="upper_arm_{tag}" type="capsule" fromto="0 0 0 0 0 {-UPPER_ARM}" size="0.05" mass="2" rgba="{RED}"/>
  <body name="forearm_{tag}" pos="0 0 {-UPPER_ARM}">
    {self.joints(ELBOW, s)}
    <geom name="forearm_{tag}" type="capsule" fromto="0 0 0 0 0 {-FOREARM}" size="0.04" mass="1.2" rgba="{SKIN}"/>
    <body name="hand_{tag}" pos="0 0 {-FOREARM}">
      {self.joints(WRIST, s)}
      <geom name="hand_{tag}" type="box" pos="0 0 {-HAND / 2}" size="0.02 0.045 {HAND / 2}" mass="0.5" rgba="{SKIN}"/>
    </body>
  </body>
</body>"""

    def head(self):
        return f"""
<body name="head" pos="0 0 {NECK_Z}">
  {self.joints(NECK)}
  <geom name="neck" type="capsule" fromto="0 0 0 0 0 0.07" size="0.045" mass="0.8" rgba="{SKIN}"/>
  <geom name="head" type="sphere" pos="0 0 0.16" size="0.105" mass="4.2" rgba="{SKIN}"/>
</body>"""

    def torso(self):
        return f"""
<body name="torso" pos="0 0 {WAIST_Z}">
  {self.joints(WAIST)}
  <geom name="torso" type="ellipsoid" pos="0 0 0.22" size="0.10 0.17 0.27" mass="28" rgba="{RED}"/>
  {self.head()}
  {self.arm(1)}
  {self.arm(-1)}
</body>"""

    def body_xml(self):
        """The whole robot, starting at the pelvis."""
        return f"""
<body name="pelvis" pos="0 0 {PELVIS_START_Z}" childclass="robot">
  <freejoint name="root"/>
  <geom name="pelvis" type="ellipsoid" pos="0 0 0.03" size="0.09 0.16 0.10" mass="12" rgba="{WHITE}"/>
  {self.torso()}
  {self.leg(1)}
  {self.leg(-1)}
</body>"""


def build_robot():
    """Return (body_xml, actuator_xml)."""
    builder = RobotBuilder()
    body = builder.body_xml()
    return body, "\n".join(builder.actuators)
