"""Rewards for walking on a speed command.

Recipe from mjlab's Unitree G1 walking task (2026): the robot is told a
forward speed and a turn rate and is paid for matching them, for staying
upright and near its default pose. Penalties: swing foot too low, foot
sliding, jerky actions. Falling just ends the episode (no big penalty, no
alive bonus): the only way to earn points is to stay up and obey the order.
Weights are the G1 ones; they are a starting point for this robot.
"""
import numpy as np

LIN_WEIGHT, LIN_STD_SQ = 2.0, 0.25      # forward/sideways speed match
ANG_WEIGHT, ANG_STD_SQ = 2.0, 0.25      # turn-rate match (walk10 under-turned by 0.22 rad/s)
UPRIGHT_WEIGHT, UPRIGHT_STD_SQ = 3.0, 0.05   # walk5 leaned back 30 deg: pay for standing tall
POSE_WEIGHT = 1.0
POSE_STD_STAND = 0.05                       # rad, every joint when standing
# Walking: how far (rad) each kind of joint may stray from the default pose.
POSE_STD_WALK = (("waist_y", 0.08), ("neck_y", 0.1), ("knee_y", 0.8), ("hip_y", 0.6), ("ankle_y", 0.3),
                 ("toe_y", 0.3), ("shoulder_y", 0.6), ("elbow_y", 0.5),
                 ("hip_x", 0.15), ("hip_z", 0.15), ("ankle_x", 0.1))
POSE_STD_OTHER = 0.15                       # trunk, neck, other arm joints
BODY_RATE_WEIGHT = 0.05
CLEARANCE, CLEARANCE_WEIGHT = 0.10, 2.0     # swing foot height target (m)
SLIP_WEIGHT = 0.1
GAIT_WEIGHT = 2.0
FREQ_SLOW, FREQ_FAST = 0.9, 1.3     # strides per second at 0.3 / 1.0 m/s
LEFT_SWING, RIGHT_SWING = (0.05, 0.45), (0.55, 0.95)   # parts of the stride
REF_WEIGHT, REF_STD = 3.0, 0.25     # follow the reference gait (rad)
HIP_FLEX = (-0.2, 0.35)             # hip swing range of the reference (rad)
KNEE_SWING, KNEE_STANCE = 0.7, 0.3  # extra knee bend while swinging / standing bend
REF_JOINTS = ("hip_y", "knee_y", "shoulder_y")   # the joints the reference covers
SELF_CONTACT_WEIGHT, SELF_CONTACT_FORCE = 1.0, 10.0   # N; mjlab G1 uses -1 above 10 N
ARM_SWING = 0.8                     # shoulder angle per hip angle (about 20 deg total swing)
NO_FLY_WEIGHT = 0.5      # both feet off the ground = running/hopping, not walking
ACTION_RATE_WEIGHT = 0.1  # mjlab: sum of squared changes over all joints
MAX_FORWARD, MAX_TURN = 1.0, 0.5            # m/s, rad/s
STAND_CHANCE = 0.2                          # share of "stand still" orders
STAND_EPISODE_CHANCE = 0.15                 # whole episodes of standing (walk10 drifted back and fell)
STAND_WEIGHT, STAND_SPEED_STD = 1.0, 0.1    # feet down and not moving, when told to stand
STAND_HEIGHT, STAND_HEIGHT_STD = 0.93, 0.04  # walk10 slowly sank 0.93 -> 0.88 m then tipped back


def track(error_sq, std_sq):
    """1 when the error is zero, falling smoothly towards 0."""
    return float(np.exp(-error_sq / std_sq))


def speed_reward(vel_xy, yaw_rate, command_xy, command_turn):
    """Match the ordered forward/sideways speed and turn rate."""
    lin_err = float(np.sum((np.asarray(vel_xy) - np.asarray(command_xy)) ** 2))
    ang_err = float((yaw_rate - command_turn) ** 2)
    return (LIN_WEIGHT * track(lin_err, LIN_STD_SQ)
            + ANG_WEIGHT * track(ang_err, ANG_STD_SQ))


def upright_reward(upright):
    """upright = cosine of the torso tilt (1 = straight)."""
    tilt = float(np.arccos(np.clip(upright, -1.0, 1.0)))
    return UPRIGHT_WEIGHT * track(tilt ** 2, UPRIGHT_STD_SQ)


def pose_std(joint_names, walking):
    """Allowed distance from the default pose, one number per joint."""
    if not walking:
        return np.full(len(joint_names), POSE_STD_STAND)
    return np.array([next((std for key, std in POSE_STD_WALK
                           if name.startswith(key)), POSE_STD_OTHER)
                     for name in joint_names])


def pose_reward(joint_pos, default_pos, std):
    """Stay near the default pose; each joint judged by its own allowance."""
    err = (np.asarray(joint_pos) - np.asarray(default_pos)) / std
    return POSE_WEIGHT * track(float(np.mean(err ** 2)), 1.0)


def body_rate_penalty(roll_pitch_rate):
    """Wobbling (roll/pitch spin of the pelvis) costs points."""
    return BODY_RATE_WEIGHT * float(np.sum(np.asarray(roll_pitch_rate) ** 2))


def clearance_penalty(foot_height, foot_speed):
    """Moving feet should pass 0.1 m above their standing height."""
    gap = (np.asarray(foot_height) - CLEARANCE) ** 2
    return CLEARANCE_WEIGHT * float(np.sum(gap * np.tanh(2.0 * np.asarray(foot_speed))))


def slip_penalty(foot_speed, on_ground):
    """A foot on the ground should not slide."""
    speed = np.asarray(foot_speed) ** 2 * np.asarray(on_ground, dtype=float)
    return SLIP_WEIGHT * float(np.sum(speed))


def no_fly_penalty(on_ground):
    """Walking always keeps one foot down (RoboNaldo's no-fly term)."""
    return NO_FLY_WEIGHT if not any(on_ground) else 0.0


def action_rate_penalty(action, last_action):
    """Jerky motor targets cost points (sum over joints, as in mjlab)."""
    diff = np.asarray(action) - np.asarray(last_action)
    return ACTION_RATE_WEIGHT * float(np.sum(diff ** 2))


def gait_freq(forward):
    """Strides per second: quicker steps for faster orders (walk7 was stuck
    near 0.7 m/s with a fixed 1 Hz stride)."""
    t = float(np.clip((forward - 0.3) / 0.7, 0.0, 1.0))
    return FREQ_SLOW + (FREQ_FAST - FREQ_SLOW) * t


def next_phase(phase, dt, freq):
    """Walking clock in [0, 1): one full stride (left then right step)."""
    return (phase + freq * dt) % 1.0


def gait_reward(phase, on_ground):
    """Follow the clock: left foot swings, then both down, right swings...

    Siekmann et al.'s periodic contact schedule: the swing foot must be in
    the air while the other one carries the body; between swings both are
    down. Standing still and hopping both score zero.
    """
    left, right = bool(on_ground[0]), bool(on_ground[1])
    if LEFT_SWING[0] <= phase < LEFT_SWING[1]:
        ok = right and not left
    elif RIGHT_SWING[0] <= phase < RIGHT_SWING[1]:
        ok = left and not right
    else:
        ok = left and right
    return GAIT_WEIGHT if ok else 0.0


def _hip_flexion(phase):
    """Reference hip flexion (rad) and swing progress (0..1, None in stance).

    Swing: the leg is brought forward. Stance: it is pushed back slowly.
    """
    start, end = LEFT_SWING
    low, high = HIP_FLEX
    if start <= phase < end:
        s = (phase - start) / (end - start)
        smooth = 0.5 - 0.5 * np.cos(np.pi * s)
        return low + (high - low) * smooth, s
    since = (phase - end) % 1.0
    return high - (high - low) * min(since / (1.0 - (end - start)), 1.0), None


def reference_pose(joint_names, phase, scale):
    """Procedural walking pose (rad) for the joints in `joint_names`.

    Signs of this robot: hip_y negative = leg forward, knee_y positive =
    bent, shoulder_y positive = arm back. Joints not listed stay at 0.
    `scale` (0.4..1) shrinks the stride for slow walking.
    """
    out = {}
    for side, offset in (("l", 0.0), ("r", 0.5)):
        flex, swing = _hip_flexion((phase + offset) % 1.0)
        knee = KNEE_STANCE if swing is None else (
            KNEE_STANCE + KNEE_SWING * np.sin(np.pi * swing))
        out[f"hip_y_{side}"] = -flex * scale
        out[f"knee_y_{side}"] = knee * scale
        out[f"shoulder_y_{side}"] = ARM_SWING * flex * scale
    return np.array([out.get(name, 0.0) for name in joint_names])


def reference_reward(joint_pos, joint_names, phase, scale):
    """Points for being close to the reference gait pose.

    Only the joints the reference describes count (hips, knees, shoulders), so
    ignoring the knees can no longer hide among 34 joints.
    """
    covered = [i for i, n in enumerate(joint_names)
               if any(n.startswith(k) for k in REF_JOINTS)]
    err = (np.asarray(joint_pos) - reference_pose(joint_names, phase, scale))[covered]
    return REF_WEIGHT * track(float(np.mean(err ** 2)), REF_STD ** 2)


def self_contact_penalty(forces):
    """One point for every hard push between two parts of the robot."""
    return SELF_CONTACT_WEIGHT * sum(f > SELF_CONTACT_FORCE for f in forces)


def sample_episode_mode(rng):
    """True for an episode where the order is always 'stand still'."""
    return bool(rng.random() < STAND_EPISODE_CHANCE)


def stand_still_reward(command, on_ground, velocity_xy, pelvis_z=STAND_HEIGHT):
    """Paid only when ordered to stand: feet down, no sliding, standing tall."""
    if any(v != 0.0 for v in command) or not all(on_ground):
        return 0.0
    return (STAND_WEIGHT
            * track(float(np.sum(np.square(velocity_xy))), STAND_SPEED_STD ** 2)
            * track((pelvis_z - STAND_HEIGHT) ** 2, STAND_HEIGHT_STD ** 2))


def sample_command(rng, always_stand=False):
    """(forward m/s, turn rad/s); sometimes (0, 0) meaning stand still."""
    if always_stand or rng.random() < STAND_CHANCE:
        return 0.0, 0.0
    return (float(rng.uniform(0.3, MAX_FORWARD)),
            float(rng.uniform(-MAX_TURN, MAX_TURN)))
