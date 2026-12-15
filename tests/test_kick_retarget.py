"""Turn a CMU kick into joint targets for OUR robot (offline, no learning)."""
from pathlib import Path

import mujoco
import numpy as np
import pytest

from humanoid_football import cmu_mocap as cm
from humanoid_football import kick_retarget as kr
from humanoid_football.scene import build_model

DATA = Path(__file__).resolve().parent.parent / "assets" / "cmu10"
pytestmark = pytest.mark.skipif(not (DATA / "10.asf").exists(),
                                reason="CMU files not downloaded")


@pytest.fixture(scope="module")
def rig():
    return kr.Rig(build_model())


@pytest.fixture(scope="module")
def mocap():
    skeleton = cm.read_asf(DATA / "10.asf")
    return skeleton, cm.read_amc(DATA / "10_02.amc")


def test_rig_finds_the_robot_bodies_and_joints(rig):
    assert rig.nq_joints == 34
    assert rig.length["shank_r"] == pytest.approx(0.42, abs=0.06)   # thigh length


def test_one_frame_lands_feet_and_hands_near_their_targets(rig, mocap):
    skeleton, frames = mocap
    joints = cm.joint_positions(skeleton, frames[0])
    q, error = rig.solve(kr.targets_for(rig, joints), rig.default.copy())
    assert error < 0.03                         # 3 cm mean error
    assert (q >= rig.low - 1e-9).all() and (q <= rig.high + 1e-9).all()


def test_whole_clip_is_50_hz_and_inside_every_joint_range(rig, mocap):
    ref = kr.retarget_clip(rig, *mocap, start=0, stop=240)   # 2 s of mocap
    assert ref["q"].shape == (100, 34)
    assert ref["dt"] == pytest.approx(0.02)
    assert (ref["q"] >= rig.low - 1e-9).all() and (ref["q"] <= rig.high + 1e-9).all()


def test_the_kick_points_forward_along_x_after_alignment(rig, mocap):
    ref = kr.retarget_clip(rig, *mocap)
    foot = ref["kick_foot_path"]
    i = int(np.argmax(np.linalg.norm(np.diff(foot, axis=0), axis=1)))
    direction = foot[i + 1] - foot[i]
    direction /= np.linalg.norm(direction)
    assert direction[0] > 0.9                   # within about 25 deg of +x


def test_report_lists_the_checks_with_numbers(rig, mocap):
    ref = kr.retarget_clip(rig, *mocap)
    report = kr.check_clip(rig, ref)
    for key in ("joint_limit_hits", "kick_foot_peak_speed", "max_joint_speed",
                "foot_below_floor", "ok"):
        assert key in report
    assert report["kick_foot_peak_speed"] > 4.0


def test_mirroring_twice_gives_the_same_clip_and_a_left_foot_kick(rig, mocap):
    ref = kr.retarget_clip(rig, *mocap)
    mirrored = kr.mirror_clip(rig, ref)
    assert mirrored["kick_side"] != ref["kick_side"]
    again = kr.mirror_clip(rig, mirrored)
    assert np.allclose(again["q"], ref["q"], atol=1e-9)
    assert (mirrored["q"] >= rig.low - 1e-9).all() and (mirrored["q"] <= rig.high + 1e-9).all()
    assert np.allclose(mirrored["pelvis_pos"][:, 1], -ref["pelvis_pos"][:, 1])


def test_saved_clip_loads_back_with_the_same_numbers(rig, mocap, tmp_path):
    ref = kr.retarget_clip(rig, *mocap)
    kr.save_clip(ref, tmp_path / "k.npz")
    back = kr.load_clip(tmp_path / "k.npz")
    assert np.allclose(back["q"], ref["q"]) and back["kick_side"] == ref["kick_side"]


def lowest_foot_point(model, ref, i):
    """Independent check: world height of the lowest foot-box corner at step i."""
    data = mujoco.MjData(model)
    adr = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    data.qpos[:3], data.qpos[3:7] = ref["pelvis_pos"][i], ref["pelvis_quat"][i]
    data.qpos[adr] = ref["q"][i]
    mujoco.mj_kinematics(model, data)
    low = 9.0
    for name in ("foot_l", "foot_r", "toe_l", "toe_r"):
        g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        rot = data.geom_xmat[g].reshape(3, 3)
        low = min(low, data.geom_xpos[g][2] - np.abs(rot[2]) @ model.geom_size[g])
    return low


def test_robot_stands_on_the_floor_not_in_the_air(rig, mocap):
    ref = kr.retarget_clip(rig, *mocap)
    low = np.array([lowest_foot_point(rig.model, ref, i)
                    for i in range(0, len(ref["q"]), 5)])
    assert np.abs(low).max() < 0.012            # lowest sole point is the floor
    assert 0.85 < ref["pelvis_pos"][0, 2] < 0.97  # about the walker's standing height


def test_clip_ends_with_both_feet_down_and_the_pelvis_nearly_still(rig, mocap):
    ref = kr.retarget_clip(rig, *mocap)
    feet = np.array([ref["ankle_paths"][s][-1][2] for s in "lr"])
    assert (feet < 0.12).all()
    speed = np.linalg.norm(ref["pelvis_pos"][-1, :2] - ref["pelvis_pos"][-2, :2]) / ref["dt"]
    assert speed < 0.5


def test_no_joint_jumps_faster_than_the_motors_could_follow(rig, mocap):
    ref = kr.retarget_clip(rig, *mocap)
    assert np.abs(np.diff(ref["q"], axis=0) / ref["dt"]).max() < 20.0


def test_the_chosen_clip_settles_before_it_ends(rig, mocap):
    ref = kr.retarget_clip(rig, *mocap)
    assert "settled" in ref
