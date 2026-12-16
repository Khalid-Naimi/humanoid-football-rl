"""Rewards for getting up from the ground.

Simplified from HoST (Huang et al., RSS 2025, arXiv 2502.08378), whose reward
groups are: task (head height, body upright; weight 2.5), style (feet under the
body), regularisation (smooth actions, low torque; weight 0.1) and post-task
(stay still after standing; weight 1). We add them into one reward (HoST uses
one critic per group, we use one critic) and keep HoST's trick of a helping
upward force on the pelvis that only works near upright (exploration aid).
Standing = pelvis >= 0.82 m AND head >= 1.35 m AND torso tilt < 26 degrees,
so kneeling does not count (Opus review, Dec 2026).
"""
import numpy as np

from humanoid_football.walk_rewards import track

STAND_PELVIS, STAND_HEAD = 0.93, 1.50      # standing heights of this robot (m)
MIN_PELVIS, MIN_HEAD, MIN_UPRIGHT = 0.82, 1.35, 0.90
HEIGHT_WEIGHT, HEIGHT_STD_PELVIS, HEIGHT_STD_HEAD = 3.0, 0.45, 0.55   # wide: hints even when lying
NARROW_STD_PELVIS, NARROW_STD_HEAD = 0.20, 0.25    # narrow: sitting is clearly worse than standing
TIME_COST, STAND_BONUS, EPISODE_STEPS = 0.5, 100.0, 400   # speed: a game is lost if getting up is slow
UPRIGHT_WEIGHT, UPRIGHT_STD_ANGLE = 3.0, 1.0       # tilt in rad
POST_WEIGHT = 2.0
POST_SPIN_STD, POST_SPEED_STD, POST_POSE_STD = 0.5, 0.4, 0.5
SUPPORT_WEIGHT, SUPPORT_SCALE, SUPPORT_MIN_HEIGHT = 1.0, 2.0, 0.5
ACTION_RATE_WEIGHT = 0.01       # HoST uses a tiny weight too; big ones freeze exploration
SELF_CONTACT_WEIGHT = 0.02
EFFORT_WEIGHT = 0.002
ASSIST_CHANCE, MAX_ASSIST = 0.5, 0.6       # share of body weight (HoST ~0.6 at the start)
ASSIST_MIN_UPRIGHT, ASSIST_MIN_Z, ASSIST_MAX_Z = 0.85, 0.35, 0.78   # below MIN_PELVIS: help never counts as standing
GRAVITY = 9.81
REF_START_CHANCE = 0.6          # share of episodes that start from a real human get-up pose
MIMIC_WEIGHT = 2.0              # reward for copying that human motion
MIMIC_JOINT_STD, MIMIC_HEIGHT_STD, MIMIC_DOWN_STD = 0.5, 0.15, 0.5


def is_standing(pelvis_z, head_z, upright):
    """Really standing: tall pelvis, tall head, torso within 26 degrees of vertical."""
    return bool(pelvis_z >= MIN_PELVIS and head_z >= MIN_HEAD
                and upright >= MIN_UPRIGHT)


def height_reward(pelvis_z, head_z):
    """HoST task reward: head and pelvis as high as when standing."""
    pelvis_gap = max(0.0, STAND_PELVIS - pelvis_z)
    head_gap = max(0.0, STAND_HEAD - head_z)
    wide = (track(pelvis_gap ** 2, HEIGHT_STD_PELVIS ** 2)
            + track(head_gap ** 2, HEIGHT_STD_HEAD ** 2)) / 2
    narrow = (track(pelvis_gap ** 2, NARROW_STD_PELVIS ** 2)
              + track(head_gap ** 2, NARROW_STD_HEAD ** 2)) / 2
    return HEIGHT_WEIGHT * (0.5 * wide + 0.5 * narrow)


def upright_reward(upright):
    """Torso straight up (HoST base orientation); a soft hint even when lying."""
    tilt = float(np.arccos(np.clip(upright, -1.0, 1.0)))
    return UPRIGHT_WEIGHT * track(tilt ** 2, UPRIGHT_STD_ANGLE ** 2)


def post_standing_reward(standing, linear_speed, spin, pose_error_sq):
    """After standing up: stay still and near the default pose (HoST post-task)."""
    if not standing:
        return 0.0
    calm = (track(float(np.sum(np.square(spin))), POST_SPIN_STD ** 2)
            + track(float(np.sum(np.square(linear_speed))), POST_SPEED_STD ** 2)) / 2
    return POST_WEIGHT * calm * track(pose_error_sq, POST_POSE_STD ** 2)


def support_reward(pelvis_z, pelvis_xy, feet_mid_xy):
    """Centre of the body over the feet (HoST foot displacement), once off the floor."""
    if pelvis_z < SUPPORT_MIN_HEIGHT:
        return 0.0
    gap = float(np.sum((np.asarray(pelvis_xy) - np.asarray(feet_mid_xy)) ** 2))
    return SUPPORT_WEIGHT * float(np.exp(-SUPPORT_SCALE * gap))


def assist_force(level, mass, upright, pelvis_z):
    """Upward help (N) on the pelvis, only when nearly upright and off the floor."""
    if (level <= 0.0 or upright < ASSIST_MIN_UPRIGHT
            or not ASSIST_MIN_Z < pelvis_z < ASSIST_MAX_Z):
        return 0.0
    return float(level * mass * GRAVITY)


def sample_assist(rng):
    """Help level for one episode: none half of the time, else 0.1..0.6 of body weight."""
    if rng.random() < ASSIST_CHANCE:
        return 0.0
    return float(rng.uniform(0.1, MAX_ASSIST))


def mimic_reward(joint_err_sq, height_err, down_err_sq):
    """Copy the human get-up: joint angles (mean squared rad), pelvis height (m), torso tilt."""
    return MIMIC_WEIGHT * (0.6 * track(joint_err_sq, MIMIC_JOINT_STD ** 2)
                           + 0.2 * track(height_err ** 2, MIMIC_HEIGHT_STD ** 2)
                           + 0.2 * track(down_err_sq, MIMIC_DOWN_STD ** 2))


def stand_bonus(step):
    """One-off payment when the robot is first up: the sooner, the more (0 at the end)."""
    return STAND_BONUS * max(0.0, 1.0 - step / EPISODE_STEPS)
