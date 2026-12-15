"""Default pose and action size for the walker.

Audit finding (Dec 2026): one action unit used to span a whole joint range, so
the policy pushed arms and knees far past the limit (99% clipped) and ended up
pressing the arms against the body. Now an action is a small change around a
natural, slightly bent pose (like mjlab's G1: knees and elbows bent).

Signs of this robot: hip_y negative = leg forward, knee_y positive = bent,
elbow_y negative = bent. Foot pitch = hip_y + knee_y + ankle_y, so the ankle
cancels the other two to keep the sole flat.
"""
import numpy as np

HIP, KNEE = -0.15, 0.3
DEFAULT_POSE = {"hip_y": HIP, "knee_y": KNEE, "ankle_y": -(HIP + KNEE),
                "elbow_y": -0.6}

# Largest change (rad) one action unit makes, per kind of joint.
ACTION_SCALE = {"hip_y": 0.6, "hip_x": 0.3, "hip_z": 0.3, "knee_y": 0.8,
                "ankle_y": 0.4, "ankle_x": 0.2, "toe_y": 0.4,
                "waist_y": 0.3, "waist_x": 0.2, "waist_z": 0.3,
                "neck_y": 0.3, "neck_x": 0.3, "neck_z": 0.3,
                "shoulder_y": 0.6, "shoulder_x": 0.4, "shoulder_z": 0.4,
                "elbow_y": 0.6, "forearm_z": 0.4,
                "wrist_y": 0.3, "wrist_x": 0.3}


def kind(joint_name):
    """'hip_y_l' -> 'hip_y' (the same kind of joint on both sides)."""
    return joint_name[:-2] if joint_name[-2:] in ("_l", "_r") else joint_name


def default_pose(joint_names):
    return np.array([DEFAULT_POSE.get(kind(n), 0.0) for n in joint_names])


def action_scale(joint_names):
    return np.array([ACTION_SCALE[kind(n)] for n in joint_names])
