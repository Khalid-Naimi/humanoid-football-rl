"""Get-up from human motion capture: start from real get-up poses and reward copying them."""
import numpy as np
import pytest

from humanoid_football import getup_rewards as gr
from humanoid_football import motion_retarget as mr
from humanoid_football.getup_env import GetUpEnv


@pytest.fixture(scope="module")
def ref_file(tmp_path_factory):
    """A fake two-clip reference: sitting-ish pose that rises to the default pose."""
    env = GetUpEnv(ref_path=None)
    n = 60
    motions = []
    for kind in ("back", "front"):
        q = np.tile(env.default_pos, (n, 1))
        q[:, 0] += np.linspace(0.6, 0.0, n)
        z = np.linspace(0.45, 0.93, n)
        pos = np.stack([np.zeros(n), np.zeros(n), z], 1)
        quat = np.tile([1.0, 0, 0, 0], (n, 1))
        motions.append({"q": q, "pelvis_pos": pos, "pelvis_quat": quat, "dt": 0.02, "kind": kind})
    path = tmp_path_factory.mktemp("ref") / "ref.npz"
    mr.save_motions(motions, path)
    return path


def test_mimic_reward_is_best_when_the_pose_matches():
    best = gr.mimic_reward(0.0, 0.0, 0.0)
    assert best == pytest.approx(gr.MIMIC_WEIGHT)
    assert gr.mimic_reward(0.5, 0.0, 0.0) < best
    assert gr.mimic_reward(0.0, 0.5, 0.0) < best
    assert gr.mimic_reward(0.0, 0.0, 1.0) < best


def test_env_works_without_a_reference_file():
    env = GetUpEnv(ref_path=None)
    env.reset(seed=0)
    assert not env._refs
    env.step(np.zeros(env.nu))


def test_reference_start_puts_the_robot_in_a_clip_pose(ref_file):
    env = GetUpEnv(ref_path=ref_file)
    assert len(env._refs) == 2
    for seed in range(6):
        _, info = env.reset(seed=seed, options={"mode": "ref"})
        assert info["mode"] == "ref" and env._ref is not None
        motion, index = env._ref
        err = np.abs(env.data.qpos[7:7 + env.nu] - motion["q"][index]).max()
        assert err < 1e-6
        assert abs(env.data.xpos[env.pelvis][2] - motion["pelvis_pos"][index][2]) < 0.05


def test_reference_starts_are_spread_over_the_clip(ref_file):
    env = GetUpEnv(ref_path=ref_file)
    starts = set()
    for seed in range(40):
        env.reset(seed=seed, options={"mode": "ref"})
        starts.add(env._ref[1])
    assert len(starts) > 10 and max(starts) < 60 * 0.9


def test_reference_episodes_report_the_mimic_error(ref_file):
    env = GetUpEnv(ref_path=ref_file)
    env.reset(seed=1, options={"mode": "ref"})
    _, reward, _, _, info = env.step(np.zeros(env.nu))
    assert "mimic" in info and 0.0 <= info["mimic"] <= gr.MIMIC_WEIGHT
    assert np.isfinite(reward)


def test_plain_episodes_have_no_mimic_term(ref_file):
    env = GetUpEnv(ref_path=ref_file)
    env.reset(seed=1, options={"mode": "back"})
    assert env._ref is None
    _, _, _, _, info = env.step(np.zeros(env.nu))
    assert "mimic" not in info


def test_random_starts_use_the_reference_about_as_often_as_set(ref_file):
    env = GetUpEnv(ref_path=ref_file)
    modes = [env.reset(seed=s)[1]["mode"] for s in range(200)]
    share = modes.count("ref") / len(modes)
    assert abs(share - gr.REF_START_CHANCE) < 0.12


def test_reference_target_stays_on_the_last_frame_after_the_clip_ends(ref_file):
    env = GetUpEnv(ref_path=ref_file)
    env.reset(seed=0, options={"mode": "ref"})
    motion, _ = env._ref
    env._ref = (motion, 10_000)
    assert np.allclose(env._ref_frame()["q"], motion["q"][-1])
