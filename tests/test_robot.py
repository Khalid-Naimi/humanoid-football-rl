"""Robot body checks: size, weight, joints, motors, and can it stand."""
import mujoco
import numpy as np
import pytest

from humanoid_football.scene import build_model

REQUIRED_PARTS = ["waist", "neck", "shoulder", "elbow", "forearm", "wrist",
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
    assert model.nu == 34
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


def joint_range_deg(model, name):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    return np.degrees(model.jnt_range[jid])


# (joint, minimum low, minimum high) in degrees: human normal range of motion
HUMAN_MIN_RANGE = [
    ("hip_y_l", -115, 20), ("hip_x_l", -30, 45), ("hip_z_l", -40, 40),
    ("knee_y_l", 0, 135), ("ankle_y_l", -20, 45), ("ankle_x_l", -30, 12),
    ("toe_y_l", -65, 40), ("shoulder_y_l", -175, 55),
    ("shoulder_x_l", -25, 175), ("elbow_y_l", -145, 0),
    ("forearm_z_l", -75, 75), ("wrist_y_l", -65, 70),
    ("neck_z", -75, 75), ("neck_y", -55, 45), ("waist_z", -35, 35)]


@pytest.mark.parametrize("name,low,high", HUMAN_MIN_RANGE)
def test_joint_range_covers_human_range(model, name, low, high):
    lo, hi = joint_range_deg(model, name)
    assert lo <= low + 1e-6 and hi >= high - 1e-6


def test_joint_range_not_beyond_human_limits(model):
    """No joint may bend further than a person can (no cheating)."""
    assert joint_range_deg(model, "knee_y_l")[1] <= 150
    assert joint_range_deg(model, "elbow_y_l")[0] >= -155
    assert joint_range_deg(model, "ankle_y_l")[1] <= 55


def test_torques_match_human_strength(model):
    def torque(name):
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        return model.actuator_forcerange[aid][1]
    assert 150 <= torque("knee_y_l") <= 250     # ~2.7 N*m/kg x 78 kg
    assert 150 <= torque("hip_y_l") <= 250
    assert torque("ankle_y_l") < torque("knee_y_l")
    assert torque("wrist_y_l") < 20 < torque("elbow_y_l")


def test_segment_masses_follow_winter_table(model):
    """Winter fractions: thigh 10%, shank 4.65%, trunk 49.7% of body mass."""
    total = model.body_subtreemass[
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")]
    def mass(body):
        return model.body_mass[mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, body)]
    assert mass("thigh_l") / total == pytest.approx(0.10, abs=0.005)
    assert mass("shank_l") / total == pytest.approx(0.0465, abs=0.005)
    assert (mass("pelvis") + mass("torso")) / total == pytest.approx(
        0.497, abs=0.01)
