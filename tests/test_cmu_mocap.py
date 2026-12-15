"""CMU subject 10 (kick soccer ball): parsing and forward kinematics."""
from pathlib import Path

import numpy as np
import pytest

from humanoid_football import cmu_mocap as cm

DATA = Path(__file__).resolve().parent.parent / "assets" / "cmu10"
pytestmark = pytest.mark.skipif(not (DATA / "10.asf").exists(),
                                reason="CMU files not downloaded")


@pytest.fixture(scope="module")
def skeleton():
    return cm.read_asf(DATA / "10.asf")


@pytest.fixture(scope="module")
def clip(skeleton):
    return cm.read_amc(DATA / "10_01.amc")


def test_skeleton_has_the_bones_we_need(skeleton):
    for name in ("lfemur", "ltibia", "lfoot", "ltoes", "rfemur", "rtibia",
                 "rfoot", "rtoes", "lhumerus", "rradius"):
        assert name in skeleton.bones
    assert skeleton.parent["rfemur"] == "rhipjoint"


def test_units_become_metres(skeleton):
    thigh = skeleton.bones["rfemur"].length
    assert 0.35 < thigh < 0.55                      # a human thigh


def test_clip_is_120_hz_with_every_bone_per_frame(clip):
    assert len(clip) == 801
    assert {"root", "rfemur", "ltibia"} <= set(clip[0])


def test_forward_kinematics_keeps_bone_lengths(skeleton, clip):
    joints = cm.joint_positions(skeleton, clip[200])
    shank = np.linalg.norm(joints["rfoot"] - joints["rtibia"])
    assert shank == pytest.approx(skeleton.bones["rtibia"].length, rel=1e-6)


def test_standing_pose_has_feet_below_the_pelvis_and_head_above(skeleton, clip):
    joints = cm.joint_positions(skeleton, clip[0])
    assert joints["rfoot"][2] < joints["root"][2] - 0.6
    assert joints["head"][2] > joints["root"][2] + 0.4


def test_clip_contains_a_kick_one_foot_gets_fast(skeleton, clip):
    paths = cm.foot_paths(skeleton, clip)
    speed = {s: cm.peak_speed(p, 120) for s, p in paths.items()}
    assert max(speed.values()) > 5.0                # a kicking foot: > 5 m/s
    assert min(speed.values()) < max(speed.values())
