"""Robot body checks: size, weight, joints, motors, and can it stand."""
import mujoco
import numpy as np
import pytest

from humanoid_football.scene import build_model

REQUIRED_PARTS = ["waist", "neck", "shoulder", "elbow", "wrist",
                  "hip", "knee", "ankle", "toe"]


@pytest.fixture(scope="module")
def model():
    return build_model()


def test_has_all_human_joint_groups(model):
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
             for i in range(model.njnt)]
    for part in REQUIRED_PARTS:
        assert any(n and n.startswith(part) for n in names), part


def test_joint_count_and_one_motor_per_joint(model):
    assert model.nu == 32
    assert model.nu == model.njnt - 2  # minus root and ball free joints


def test_robot_weighs_like_an_adult(model):
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    mass = model.body_subtreemass[body_id]
    assert 65 < mass < 90


def test_standing_height_is_adult(model):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "head")
    top = data.geom_xpos[gid][2] + model.geom_size[gid][0]
    assert 1.70 < top < 1.80


def test_motor_torque_is_limited_and_realistic(model):
    limit = model.actuator_forcerange
    assert np.all(limit[:, 1] > 0) and np.all(limit[:, 1] <= 250)
    assert np.all(limit[:, 0] == -limit[:, 1])


def test_feet_have_toe_joints_and_flat_soles(model):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for side in ("l", "r"):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"foot_{side}")
        sole = data.geom_xpos[gid][2] - model.geom_size[gid][2]
        assert abs(sole) < 0.01


def test_stands_one_second_holding_neutral_pose(model):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    data.ctrl[:] = 0.0
    for _ in range(500):
        mujoco.mj_step(model, data)
    assert data.qpos[2] > 0.85
    assert np.all(np.isfinite(data.qpos))
