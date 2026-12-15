"""Default pose and action sizes for the walker (Opus audit, Dec 2026)."""
import mujoco
import numpy as np
import pytest

from humanoid_football import walk_pose
from humanoid_football.scene import build_model


@pytest.fixture(scope="module")
def model():
    return build_model()


@pytest.fixture(scope="module")
def names(model):
    return [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            for i in range(model.nu)]


def test_default_pose_is_bent_not_locked_at_the_limits(names):
    pose = dict(zip(names, walk_pose.default_pose(names)))
    assert pose["knee_y_l"] >= 0.2 and pose["knee_y_r"] >= 0.2
    assert pose["elbow_y_l"] <= -0.4 and pose["elbow_y_r"] <= -0.4
    assert pose["hip_y_l"] == pose["hip_y_r"]


def test_default_pose_is_inside_every_joint_range(model, names):
    pose = walk_pose.default_pose(names)
    for i, name in enumerate(names):
        low, high = model.jnt_range[model.actuator_trnid[i, 0]]
        assert low < pose[i] < high or pose[i] == 0.0, name


def test_default_pose_keeps_the_foot_flat(names):
    """Foot pitch = hip + knee + ankle (all turn about the same axis)."""
    pose = dict(zip(names, walk_pose.default_pose(names)))
    assert pose["hip_y_l"] + pose["knee_y_l"] + pose["ankle_y_l"] == pytest.approx(0.0)


def test_action_scales_are_small_changes_not_whole_joint_ranges(model, names):
    scale = walk_pose.action_scale(names)
    assert (scale > 0).all()
    for i, name in enumerate(names):
        low, high = model.jnt_range[model.actuator_trnid[i, 0]]
        assert scale[i] <= 0.5 * (high - low) + 1e-9, name
    assert dict(zip(names, scale))["knee_y_l"] > dict(zip(names, scale))["hip_x_l"]
