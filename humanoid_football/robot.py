"""Adult robot (1.75 m, 78 kg) written as MuJoCo XML text.

Body size, joint positions and shapes come from the real human mesh
(human_body.py). Joint ranges, torques and masses are tables below.

Sources
  [W] Winter, Biomechanics of Human Movement: segment mass fractions.
  [R] Range-of-motion norms (CDC Joint ROM Study, AAOS-style tables), degrees.
  [T] Peak isokinetic torque per kg (hip ext ~2.55, hip flex ~2.3, knee ext
      ~2.7, knee flex ~1.7 N*m/kg) x BODY_MASS. Other torques are estimates.

Joint sign rule: left-side ranges are written once; for the right side,
rotations about x and z are mirrored (range flipped).
"""
import math
from dataclasses import dataclass

import numpy as np

from humanoid_football.body_mesh import geoms_xml
from humanoid_football.human_body import human_body
from humanoid_football.human_segments import split_side

AXIS_VECTOR = {"x": "1 0 0", "y": "0 1 0", "z": "0 0 1"}
BODY_MASS = 78.0

# segment mass as share of body mass [W] (head includes neck)
FRACTION = {"pelvis": 0.142, "torso": 0.355, "head": 0.081,
            "upper_arm": 0.028, "forearm": 0.016, "hand": 0.006,
            "thigh": 0.100, "shank": 0.0465, "foot": 0.0125, "toe": 0.002}
START_CLEARANCE = 0.005


def mass(segment):
    """Mass in kg of one body segment."""
    return round(FRACTION[split_side(segment)[0]] * BODY_MASS, 3)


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



# joints per body, and the body tree (parent -> children)
JOINTS = {"torso": WAIST, "head": NECK, "upper_arm": SHOULDER_J,
          "forearm": ELBOW + FOREARM_J, "hand": WRIST, "thigh": HIP,
          "shank": KNEE, "foot": ANKLE, "toe": TOE}
CHILDREN = {"pelvis": ["torso", "thigh_l", "thigh_r"],
            "torso": ["head", "upper_arm_l", "upper_arm_r"]}
for _side in ("l", "r"):
    CHILDREN.update({f"upper_arm_{_side}": [f"forearm_{_side}"],
                     f"forearm_{_side}": [f"hand_{_side}"],
                     f"thigh_{_side}": [f"shank_{_side}"],
                     f"shank_{_side}": [f"foot_{_side}"],
                     f"foot_{_side}": [f"toe_{_side}"]})
FOOT_FRICTION = 'friction="1.2 0.01 0.001"'


def fmt(values):
    return " ".join(f"{float(v):.5f}" for v in np.ravel(values))


class RobotBuilder:
    """Builds the body XML and the matching motor (actuator) XML."""

    def __init__(self):
        self.body = human_body()
        self.actuators = []

    def joints(self, specs, side=None):
        """XML for a group of hinge joints; also records their motors."""
        out = []
        for spec in specs:
            name = spec.name + (f"_{side}" if side else "")
            lo, hi = spec.range_for(-1 if side == "r" else 1)
            out.append(f'<joint name="{name}" axis="{AXIS_VECTOR[spec.axis]}" '
                       f'range="{lo} {hi}"/>')
            kp = 2.5 * spec.torque
            self.actuators.append(
                f'<position name="{name}" joint="{name}" kp="{kp}" '
                f'kv="{0.1 * kp}" ctrlrange="{lo} {hi}" '
                f'forcerange="{-spec.torque} {spec.torque}"/>')
        return "\n".join(out)

    def collider_xml(self, segment):
        """Hidden physics shape of one segment (fitted to the human mesh)."""
        spec = self.body.collider[segment]
        base = split_side(segment)[0]
        shape = (f'type="{spec["type"]}" size="{fmt(spec["size"])}" '
                 f'mass="{mass(segment)}"')
        place = (f'fromto="{fmt(spec["fromto"])}"' if "fromto" in spec
                 else f'pos="{fmt(spec["pos"])}"')
        friction = FOOT_FRICTION if base in ("foot", "toe") else ""
        return f'<geom name="{segment}" {shape} {place} {friction}/>'

    def placement(self, segment, parent):
        """pos / euler attributes of a body inside its parent."""
        body = self.body
        if parent is None:
            top = body.origin[segment]
            return f'pos="0 0 {top[2] + START_CLEARANCE:.5f}"'
        offset = (body.origin[segment] - body.origin[parent]) @ body.frame[parent]
        rel = body.frame[parent].T @ body.frame[segment]
        text = f'pos="{fmt(offset)}"'
        if not np.allclose(rel, np.eye(3)):
            angle = math.atan2(rel[2, 1], rel[1, 1])
            text += f' euler="{angle:.6f} 0 0"'
        return text

    def body_xml(self, segment="pelvis", parent=None):
        """One body with its joints, shapes and (recursively) its children."""
        base, side = split_side(segment)
        joints = ('<freejoint name="root"/>' if parent is None
                  else self.joints(JOINTS[base], side or None))
        childclass = ' childclass="robot"' if parent is None else ""
        kids = "\n".join(self.body_xml(c, segment)
                         for c in CHILDREN.get(segment, []))
        return (f'<body name="{segment}" {self.placement(segment, parent)}'
                f'{childclass}>\n{joints}\n{self.collider_xml(segment)}\n'
                f'{geoms_xml(base, side)}\n{kids}\n</body>')


def build_robot():
    """Return (body_xml, actuator_xml)."""
    builder = RobotBuilder()
    body = builder.body_xml()
    return body, "\n".join(builder.actuators)
