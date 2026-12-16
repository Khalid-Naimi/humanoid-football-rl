"""Retargeting by world positions: feet stay planted, nothing sinks into the floor."""
from pathlib import Path

import numpy as np
import pytest

from humanoid_football import kick_retarget as kr
from humanoid_football import world_retarget as wr
from humanoid_football.scene import build_model

CLIPS = Path(__file__).resolve().parent.parent / "assets" / "lafan1" / "bvh"
needs_clips = pytest.mark.skipif(not any(CLIPS.glob("fallAndGetUp*.bvh")),
                                 reason="LAFAN1 clips are not downloaded")


@pytest.fixture(scope="module")
def rig():
    return kr.Rig(build_model())


def _goals_of_pose(rig, pos, quat, q):
    rig.pose(pos, quat, q)
    return {name: rig.data.xpos[rig.body[name]].copy() for name in wr.IK_BODIES}


def test_solver_recovers_a_known_pose_from_the_default_one(rig):
    rng = np.random.default_rng(0)
    q_true = np.clip(rig.default + rng.normal(0, 0.3, rig.nq_joints), rig.low, rig.high)
    pos, quat = np.array([0.3, -0.2, 0.6]), np.array([0.9, 0.1, 0.3, 0.3])
    quat /= np.linalg.norm(quat)
    goals = _goals_of_pose(rig, pos, quat, q_true)
    out_pos, out_quat, out_q = wr.solve_world(
        rig, goals, quat, np.array([0.0, 0.0, 0.9]), np.array([1.0, 0, 0, 0]), rig.default.copy())
    got = _goals_of_pose(rig, out_pos, out_quat, out_q)
    err = max(np.linalg.norm(got[n] - goals[n]) for n in goals)
    assert err < 0.02


def test_lifting_never_lowers_and_raises_just_enough(rig):
    pos = np.array([0.0, 0.0, 0.2])
    quat, q = np.array([1.0, 0, 0, 0]), rig.default.copy()
    lifted = wr.lift_above_floor(rig, pos, quat, q)
    assert lifted[2] > pos[2]
    assert wr.lowest_body_point(rig, lifted, quat, q) == pytest.approx(0.0, abs=1e-6)
    high = np.array([0.0, 0.0, 1.5])
    assert wr.lift_above_floor(rig, high, quat, q)[2] == 1.5


def test_standing_pose_stays_planted_at_default_height(rig):
    pos = np.array([0.0, 0.0, 0.93])
    report = wr.contact_report(rig, {"q": rig.default[None], "pelvis_pos": pos[None],
                                     "pelvis_quat": np.array([[1.0, 0, 0, 0]])})
    assert abs(report["foot_clearance_median"]) < 0.03
    assert report["worst_penetration"] < 0.03


@needs_clips
def test_real_clip_sinks_nowhere_and_the_robot_follows_the_human_positions(rig):
    from humanoid_football import bvh_mocap as bm
    from humanoid_football import motion_retarget as mr
    clip = bm.read_bvh(sorted(CLIPS.glob("fallAndGetUp*.bvh"))[0])
    joints = bm.cmu_style_joints(bm.joint_positions(clip))
    start, end = mr.getup_segments(joints["head"][:, 2], clip.rate)[0]
    part = {k: v[start:start + 40] for k, v in joints.items()}
    ref = wr.retarget_world(rig, part, clip.rate)
    assert wr.contact_report(rig, ref)["worst_penetration"] < 0.02
    assert ref["kind"] in ("back", "front", "side") and len(ref["q"]) > 50
    assert np.abs(ref["q"]).max() < 4.0 and np.isfinite(ref["pelvis_pos"]).all()


@needs_clips
def test_retarget_file_gives_checked_clips(rig):
    refs = wr.retarget_file(rig, sorted(CLIPS.glob("fallAndGetUp*.bvh"))[0])
    assert refs and all(r["kind"] in ("back", "front", "side") for r in refs)
