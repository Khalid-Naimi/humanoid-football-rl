"""LAFAN1 BVH files: parsing, forward kinematics and the joint names the retargeter uses."""
from pathlib import Path

import numpy as np
import pytest

from humanoid_football import bvh_mocap as bm

BVH = Path(__file__).resolve().parent.parent / "assets" / "lafan1" / "bvh"
TINY = """HIERARCHY
ROOT Hips
{
	OFFSET 0.0 100.0 0.0
	CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation
	JOINT Arm
	{
		OFFSET 10.0 0.0 0.0
		CHANNELS 3 Zrotation Yrotation Xrotation
		End Site
		{
			OFFSET 20.0 0.0 0.0
		}
	}
}
MOTION
Frames: 2
Frame Time: 0.0333333
0 100 0 0 0 0 0 0 0
0 100 0 90 0 0 0 0 0
"""


@pytest.fixture
def tiny(tmp_path):
    path = tmp_path / "tiny.bvh"
    path.write_text(TINY)
    return bm.read_bvh(path)


def test_header_and_units(tiny):
    assert tiny.names == ["Hips", "Arm"]
    assert tiny.parent == [-1, 0]
    assert tiny.rate == pytest.approx(30.0, rel=1e-3)
    assert len(tiny.motion) == 2
    assert tiny.offset[1] == pytest.approx([0.10, 0.0, 0.0])      # cm -> m


def test_rest_pose_positions_are_z_up(tiny):
    pos = bm.joint_positions(tiny)
    assert pos["Hips"][0] == pytest.approx([0.0, 0.0, 1.0])       # height 1 m is z
    assert pos["Arm"][0] == pytest.approx([0.10, 0.0, 1.0])


def test_root_rotation_about_the_bvh_z_axis_lifts_the_arm_up(tiny):
    arm = bm.joint_positions(tiny)["Arm"][1]       # first channel = Z rotation, 90 degrees
    assert arm == pytest.approx([0.0, 0.0, 1.10], abs=1e-9)


def test_arrays_cover_every_frame(tiny):
    pos = bm.joint_positions(tiny)
    assert pos["Hips"].shape == (2, 3)


@pytest.mark.skipif(not (BVH / "fallAndGetUp1_subject1.bvh").exists(),
                    reason="LAFAN1 not downloaded")
def test_real_clip_gives_the_cmu_style_joint_names():
    clip = bm.read_bvh(BVH / "fallAndGetUp1_subject1.bvh")
    joints = bm.cmu_style_joints(bm.joint_positions(clip))
    for key in ("root", "lfemur", "rfemur", "ltibia", "lfoot", "ltoes", "lradius",
                "lhumerus", "lwrist", "lowerneck", "end_lowerback", "head"):
        assert key in joints
    height = joints["head"][:, 2]
    assert 1.4 < np.percentile(height, 95) < 2.0                  # a standing human head
    thigh = np.linalg.norm(joints["ltibia"] - joints["lfemur"], axis=1)
    assert 0.35 < thigh.mean() < 0.55 and thigh.std() < 0.01      # bones keep their length
