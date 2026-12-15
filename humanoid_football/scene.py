"""Pitch, goals and ball, plus the full MuJoCo scene (robot included)."""
import mujoco

from humanoid_football.robot import START_CLEARANCE, build_robot
from humanoid_football.skin_xml import skin_xml

GOAL_WIDTH = 7.32       # metres, between posts
GOAL_HEIGHT = 2.44
GOAL_DEPTH = 2.0
BALL_RADIUS = 0.11
BALL_MASS = 0.43
LINE_WIDTH = 0.06
# Rolling friction (m, needs condim 6) and contact softness (bounce): calibrated
# by tests/test_ball_physics.py (5 m/s roll stops after about 15 m, 2 m drop bounces ~1.2 m).
BALL_ROLLING_FRICTION = 0.013
BALL_SOLREF = "-3000 -6"       # direct stiffness N/m and damping N s/m (mixes with the floor)
TIMESTEP = 0.002


def _flat_line(name, pos, half_x, half_y):
    """White painted line: visible only, no collision."""
    return (f'<geom name="{name}" type="box" pos="{pos[0]} {pos[1]} 0.002" '
            f'size="{half_x} {half_y} 0.001" rgba="1 1 1 1" '
            f'contype="0" conaffinity="0"/>')


def _markings(length, width):
    half_l, half_w = length / 2, width / 2
    return "\n".join([
        _flat_line("touchline_n", (0, half_w), half_l, LINE_WIDTH),
        _flat_line("touchline_s", (0, -half_w), half_l, LINE_WIDTH),
        _flat_line("goalline_east", (half_l, 0), LINE_WIDTH, half_w),
        _flat_line("goalline_west", (-half_l, 0), LINE_WIDTH, half_w),
        _flat_line("halfway", (0, 0), LINE_WIDTH, half_w),
        '<geom name="centre_spot" type="cylinder" pos="0 0 0.002" '
        'size="0.15 0.001" rgba="1 1 1 1" contype="0" conaffinity="0"/>',
    ])


def _goal(name, x_line, direction):
    """One goal: two posts, crossbar and a net (back, sides, roof)."""
    half_w, h, depth = GOAL_WIDTH / 2, GOAL_HEIGHT, GOAL_DEPTH
    x_back = x_line + direction * depth
    x_mid = x_line + direction * depth / 2
    post = 'type="capsule" size="0.06" rgba="1 1 1 1" contype="1" conaffinity="1"'
    net = 'type="box" rgba="1 1 1 0.2" contype="1" conaffinity="1"'
    return f"""
<geom name="{name}_post_n" {post} fromto="{x_line} {half_w} 0 {x_line} {half_w} {h}"/>
<geom name="{name}_post_s" {post} fromto="{x_line} {-half_w} 0 {x_line} {-half_w} {h}"/>
<geom name="{name}_crossbar" {post} fromto="{x_line} {-half_w} {h} {x_line} {half_w} {h}"/>
<geom name="{name}_net_back" {net} pos="{x_back} 0 {h / 2}" size="0.01 {half_w} {h / 2}"/>
<geom name="{name}_net_n" {net} pos="{x_mid} {half_w} {h / 2}" size="{depth / 2} 0.01 {h / 2}"/>
<geom name="{name}_net_s" {net} pos="{x_mid} {-half_w} {h / 2}" size="{depth / 2} 0.01 {h / 2}"/>
<geom name="{name}_net_roof" {net} pos="{x_mid} 0 {h}" size="{depth / 2} {half_w} 0.01"/>"""


def _ball():
    return f"""
<body name="ball" pos="0 0 {BALL_RADIUS}">
  <joint name="ball_free" type="free" damping="0"/>
  <geom name="ball" type="sphere" size="{BALL_RADIUS}" mass="{BALL_MASS}"
        rgba="1 0.5 0 1" contype="1" conaffinity="3" condim="6"
        friction="0.7 0.005 {BALL_ROLLING_FRICTION}" solref="{BALL_SOLREF}"/>
</body>"""


def build_scene_xml(pitch_length=30.0, pitch_width=20.0):
    """Full MuJoCo XML text: pitch + goals + ball + robot + motors."""
    body, actuators = build_robot()
    half_l, half_w = pitch_length / 2, pitch_width / 2
    return f"""
<mujoco model="humanoid_football">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{TIMESTEP}" integrator="implicitfast" gravity="0 0 -9.81"/>
  <visual><global offwidth="1280" offheight="720"/></visual>
  <default>
    <default class="robot">
      <geom contype="2" conaffinity="3" condim="3" friction="0.9 0.005 0.0001" group="3"/>
      <joint type="hinge" damping="0.5" armature="0.02" frictionloss="0.1"/>
    </default>
    <default class="visual">
      <geom type="mesh" contype="0" conaffinity="0" group="1" mass="0"/>
    </default>
  </default>
  <asset>

    <texture name="grass" type="2d" builtin="checker" rgb1="0.20 0.50 0.20"
             rgb2="0.17 0.45 0.17" width="256" height="256"/>
    <material name="grass" texture="grass" texuniform="true" texrepeat="1 1"/>
  </asset>
  {skin_xml(START_CLEARANCE)}
  <worldbody>
    <light directional="true" dir="-0.4 -0.25 -1" diffuse="0.75 0.75 0.75"
           specular="0.15 0.15 0.15"/>
    <light directional="true" dir="0.35 0.3 -0.6" diffuse="0.35 0.35 0.38"
           specular="0 0 0" castshadow="false"/>
    <geom name="floor" type="plane" size="{half_l + 6} {half_w + 6} 0.1"
          material="grass" contype="1" conaffinity="1" friction="0.8 0.005 0.0001"/>
    {_markings(pitch_length, pitch_width)}
    {_goal("goal_east", half_l, 1)}
    {_goal("goal_west", -half_l, -1)}
    {body}
    {_ball()}
  </worldbody>
  <contact>
    <pair geom1="upper_arm_l" geom2="torso"/>
    <pair geom1="upper_arm_r" geom2="torso"/>
  </contact>
  <actuator>
    {actuators}
  </actuator>
</mujoco>"""


def build_model(pitch_length=30.0, pitch_width=20.0):
    return mujoco.MjModel.from_xml_string(
        build_scene_xml(pitch_length, pitch_width))


def ball_in_goal(pos, pitch_length):
    """+1 ball inside east goal (our attack), -1 inside west goal, else 0."""
    x, y, z = pos
    inside_mouth = abs(y) < GOAL_WIDTH / 2 and z < GOAL_HEIGHT
    if inside_mouth and x > pitch_length / 2:
        return 1
    if inside_mouth and x < -pitch_length / 2:
        return -1
    return 0


def ball_out(pos, pitch_length, pitch_width):
    """True when the whole ball is over a line (goal mouth does not count)."""
    x, y, _ = pos
    over = (abs(x) > pitch_length / 2 + BALL_RADIUS
            or abs(y) > pitch_width / 2 + BALL_RADIUS)
    return bool(over and ball_in_goal(pos, pitch_length) == 0)


def player_out(pelvis_pos, pitch_length, pitch_width):
    """True when the player's hips are beyond a touchline or goal line."""
    return bool(abs(pelvis_pos[0]) > pitch_length / 2
                or abs(pelvis_pos[1]) > pitch_width / 2)
