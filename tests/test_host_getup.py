"""HoST-style get-up: no clips, reward groups, a pull on the body that fades as he succeeds."""
import numpy as np
import pytest

from humanoid_football import getup_curriculum as cur
from humanoid_football import multicritic as mc
from humanoid_football.getup_env import GetUpEnv
from humanoid_football.host_getup_env import HOST_EPISODE_STEPS, HostGetUpEnv


def test_never_uses_clips_and_has_a_ten_second_episode():
    env = HostGetUpEnv()
    assert not env._refs and env.max_steps == HOST_EPISODE_STEPS == 500
    modes = {env._pick_mode() for _ in range(300)}
    assert modes <= {"back", "front", "side", "random", "squat"}


def test_observation_is_the_plain_getup_one():
    assert HostGetUpEnv().observation_space.shape == GetUpEnv(ref_path=None).observation_space.shape


def test_step_reports_one_reward_per_group_that_adds_up():
    env = HostGetUpEnv()
    env.reset(seed=0, options={"mode": "back", "assist": 0.0})
    _, reward, _, _, info = env.step(np.zeros(env.nu))
    groups = info["group_rewards"]
    assert groups.shape == (mc.N_GROUPS,)
    assert reward == pytest.approx(float(groups.sum()))


def test_pull_starts_full_and_pushes_the_pelvis_up_from_the_floor():
    env = HostGetUpEnv()
    env.reset(seed=0, options={"mode": "back"})
    assert env.assist == 1.0
    env.step(np.zeros(env.nu))
    assert env.data.xfrc_applied[env.pelvis, 2] == pytest.approx(env._mass * 9.81, rel=1e-6)


def test_pull_never_acts_at_standing_height():
    env = HostGetUpEnv()
    assert env._help_force(0.85) == 0.0


def test_pull_shrinks_after_a_window_of_successful_tries():
    env = HostGetUpEnv()
    for seed in range(cur.WINDOW):
        env.reset(seed=seed, options={"mode": "back"})
        env.step(np.zeros(env.nu))
        env.first_stand_step = 3            # pretend this try ended standing
    env.reset(seed=99, options={"mode": "back"})
    assert env._difficulty.value == pytest.approx(cur.UP_STEP)
    env.step(np.zeros(env.nu))
    assert env.data.xfrc_applied[env.pelvis, 2] < env._mass * 9.81


def test_squat_tries_do_not_count_for_the_pull_curriculum():
    env = HostGetUpEnv()
    for seed in range(cur.WINDOW + 2):
        env.reset(seed=seed, options={"mode": "squat"})
        env.step(np.zeros(env.nu))
        env.first_stand_step = 3
    env.reset(seed=1, options={"mode": "squat"})
    assert env._difficulty.value == 0.0


def test_gate_style_options_turn_the_pull_off():
    env = HostGetUpEnv()
    env.reset(seed=0, options={"mode": "back", "assist": 0.0})
    env.step(np.zeros(env.nu))
    assert env.data.xfrc_applied[env.pelvis, 2] == 0.0


def test_clip_version_has_five_groups_and_the_target_block(tmp_path):
    from humanoid_football import motion_retarget as mr
    from humanoid_football.getup_track_env import TARGET_DIMS
    from humanoid_football.host_getup_env import HostTrackGetUpEnv
    plain = HostGetUpEnv()
    env = HostTrackGetUpEnv(ref_path=None)
    n = 40
    q = np.tile(env.default_pos, (n, 1))
    pos = np.stack([np.zeros(n), np.zeros(n), np.linspace(0.3, 0.93, n)], 1)
    quat = np.tile([1.0, 0, 0, 0], (n, 1))
    motions = [{"q": q, "pelvis_pos": pos, "pelvis_quat": quat, "dt": 0.02, "kind": k}
               for k in ("back", "front", "side")]
    path = tmp_path / "ref.npz"
    mr.save_motions(motions, path)
    env = HostTrackGetUpEnv(ref_path=path)
    obs, _ = env.reset(seed=0, options={"mode": "back"})
    assert len(obs) == plain.observation_space.shape[0] + TARGET_DIMS and env._ref is not None
    _, reward, _, _, info = env.step(np.zeros(env.nu))
    assert info["group_rewards"].shape == (5,)
    assert reward == pytest.approx(float(info["group_rewards"].sum()))
    assert info["group_rewards"][4] == pytest.approx(info["mimic"])
