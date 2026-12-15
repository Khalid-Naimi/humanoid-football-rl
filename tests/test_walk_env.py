"""Speed-command walking environment."""
import mujoco
import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from humanoid_football.walk_env import COMMAND_STEPS, WalkEnv


@pytest.fixture(scope="module")
def env():
    e = WalkEnv()
    e.reset(seed=0)
    return e


def test_gymnasium_checker_passes():
    check_env(WalkEnv(), skip_render_check=True)


def test_command_is_part_of_the_observation():
    e = WalkEnv()
    obs, _ = e.reset(seed=1)
    cmd = np.array([e.command[0], 0.0, e.command[1]])
    assert np.allclose(obs[-e.nu - 5:-e.nu - 2], cmd)
    assert np.allclose(obs[-e.nu - 2:-e.nu], [np.sin(2 * np.pi * e.phase),
                                              np.cos(2 * np.pi * e.phase)])


def test_ball_is_not_in_the_way():
    e = WalkEnv()
    e.reset(seed=2)
    assert np.linalg.norm(e._ball_pos()[:2]) > 50.0


def test_standing_for_a_second_does_not_fall(env):
    env.reset(seed=3)
    env.command = (0.0, 0.0)
    for _ in range(50):
        _, reward, done, *_ = env.step(np.zeros(env.nu))
        assert not done
    assert reward > 3.0              # standing ordered-to-stand pays well


def test_both_feet_touch_the_floor_at_start(env):
    env.reset(seed=4)
    for _ in range(3):
        env.step(np.zeros(env.nu))
    assert env._feet_on_ground() == [True, True]


def test_tilting_past_70_degrees_ends_the_episode():
    e = WalkEnv()
    e.reset(seed=5)
    tilt = np.radians(80)
    e.data.qpos[3:7] = [np.cos(tilt / 2), 0, np.sin(tilt / 2), 0]
    _, _, done, *_ = e.step(np.zeros(e.nu))
    assert done


def test_command_changes_every_few_seconds():
    e = WalkEnv()
    e.reset(seed=6)
    seen = {e.command}
    for _ in range(COMMAND_STEPS * 6):
        _, _, done, trunc, _ = e.step(np.zeros(e.nu))
        seen.add(e.command)
        if done:
            e.reset()
    assert len(seen) > 1


def test_zero_action_means_the_default_pose():
    e = WalkEnv()
    e.reset(seed=7)
    e.step(np.zeros(e.nu))
    assert np.allclose(e.data.ctrl, np.clip(e.default_pos, *e.model.actuator_ctrlrange.T))


def test_a_full_action_is_a_small_step_from_the_default_pose():
    e = WalkEnv()
    e.reset(seed=8)
    e.step(np.ones(e.nu))
    low, high = e.model.actuator_ctrlrange.T
    want = np.clip(e.default_pos + e.action_scale, low, high)
    assert np.allclose(e.data.ctrl, want)
    assert (np.abs(e.data.ctrl - e.default_pos) <= 0.85).all()


def test_robot_spawns_in_the_bent_default_pose_with_flat_feet():
    e = WalkEnv()
    e.reset(seed=9)
    assert np.allclose(e.data.qpos[7:7 + e.nu], e.default_pos, atol=0.1)
    for _ in range(3):
        e.step(np.zeros(e.nu))
    assert e._feet_on_ground() == [True, True]
    assert 0.8 < e.data.xpos[e.pelvis][2] < 0.95


def test_no_body_part_touches_another_when_standing():
    e = WalkEnv()
    e.reset(seed=10)
    for _ in range(10):
        e.step(np.zeros(e.nu))
    assert e._self_contact_count() == 0


def test_pushing_an_arm_into_the_body_is_counted_as_self_contact():
    e = WalkEnv()
    e.reset(seed=11)
    names = [mujoco.mj_id2name(e.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
             for i in range(e.nu)]
    hits = 0
    for joint, sign in (("shoulder_x_l", -1.0), ("shoulder_x_l", 1.0)):
        e.reset(seed=11)
        action = np.zeros(e.nu)
        action[names.index(joint)] = sign
        action[names.index("shoulder_y_l")] = -1.0
        action[names.index("elbow_y_l")] = -1.0
        for _ in range(60):
            e.step(action)
        hits = max(hits, e._self_contact_count())
    assert hits > 0


def test_standing_episodes_keep_the_stand_order_for_the_whole_episode():
    e = WalkEnv()
    for seed in range(30):
        e.reset(seed=seed)
        if e._stand_episode:
            for _ in range(3):
                e.steps = 250 * 3
                e._score(np.zeros(e.nu))
                assert e.command == (0.0, 0.0)
            return
    raise AssertionError("no stand-still episode in 30 tries")
