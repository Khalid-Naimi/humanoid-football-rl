"""The ball must behave like a real football: roll to a stop, bounce, fly with drag and spin.

Numbers are calibrated guesses (see DESIGN.md), the tests only guard the range.
"""
import mujoco
import numpy as np

from humanoid_football.ball_air import (BALL_AREA, BallAir, air_force,
                                        drag_coefficient)
from humanoid_football.env import FootballEnv
from humanoid_football.scene import BALL_RADIUS, build_model


def _ball_ids(model):
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")
    joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
    return body, model.jnt_qposadr[joint], model.jnt_dofadr[joint]


def _free_ball(pos, vel=(0, 0, 0), spin=(0, 0, 0)):
    """Model + data with only the ball placed (robot left where it spawns)."""
    model = build_model()
    data = mujoco.MjData(model)
    body, q, v = _ball_ids(model)
    data.qpos[q:q + 3] = pos
    data.qpos[q + 3:q + 7] = [1, 0, 0, 0]
    data.qvel[v:v + 3] = vel
    data.qvel[v + 3:v + 6] = spin
    mujoco.mj_forward(model, data)
    return model, data, body, v


def test_drag_opposes_motion_and_is_realistic_at_25_ms():
    force = air_force(np.array([25.0, 0, 0]), np.zeros(3))
    assert force[0] < 0 and abs(force[1]) < 1e-9 and abs(force[2]) < 1e-9
    decel = -force[0] / 0.43
    assert 6.0 < decel < 11.0          # a hard shot loses about 8 m/s per second


def test_drag_is_bigger_for_a_slow_ball_than_the_crisis_speed():
    assert drag_coefficient(5.0) > drag_coefficient(20.0)
    assert 0.2 <= drag_coefficient(20.0) <= 0.3
    assert 0.4 <= drag_coefficient(5.0) <= 0.55


def test_topspin_pushes_the_ball_down_and_backspin_up():
    top = air_force(np.array([20.0, 0, 0]), np.array([0, 60.0, 0]))
    back = air_force(np.array([20.0, 0, 0]), np.array([0, -60.0, 0]))
    assert top[2] < 0 < back[2]


def test_sidespin_curves_the_ball_sideways():
    left = air_force(np.array([20.0, 0, 0]), np.array([0, 0, 60.0]))
    assert left[1] > 0                  # spin about +z (counter-clockwise from above) curves left


def test_no_force_when_the_ball_is_still():
    assert np.allclose(air_force(np.zeros(3), np.zeros(3)), 0.0)


def test_magnus_force_never_exceeds_a_sane_limit():
    force = air_force(np.array([30.0, 0, 0]), np.array([0, 500.0, 0]))
    assert np.linalg.norm(force) < 0.5 * 1.2 * BALL_AREA * 900 * 1.0


def test_a_rolling_ball_stops_after_a_realistic_distance():
    model, data, body, v = _free_ball([4.0, 6.0, BALL_RADIUS],
                                      vel=(5, 0, 0), spin=(0, 5 / BALL_RADIUS, 0))
    air, x0 = BallAir(model), 4.0
    for _ in range(int(25 / model.opt.timestep)):
        air.apply(data)
        mujoco.mj_step(model, data)
    travelled = data.xpos[body][0] - x0
    speed = np.linalg.norm(data.cvel[body][3:6])
    assert 8.0 < travelled < 22.0       # 5 m/s roll on grass: about 15 m
    assert speed < 0.05


def test_the_ball_does_not_roll_forever_without_air_either():
    model, data, body, v = _free_ball([4.0, 6.0, BALL_RADIUS],
                                      vel=(5, 0, 0), spin=(0, 5 / BALL_RADIUS, 0))
    for _ in range(int(40 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    assert np.linalg.norm(data.cvel[body][3:6]) < 0.05


def test_ball_dropped_from_two_metres_bounces_back_about_1_2_metres():
    model, data, body, v = _free_ball([4.0, 6.0, 2.0])
    air, peak, bounced = BallAir(model), 0.0, False
    for _ in range(int(3 / model.opt.timestep)):
        air.apply(data)
        mujoco.mj_step(model, data)
        z = data.xpos[body][2] - BALL_RADIUS
        if data.cvel[body][5] > 0.5:
            bounced = True
        if bounced:
            peak = max(peak, z)
    assert 0.9 < peak < 1.5


def test_env_applies_air_forces_to_a_flying_ball():
    env = FootballEnv(stage=0)
    env.reset(seed=0)
    env.put_ball([5.0, 5.0, 3.0], vel=(20.0, 0.0, 0.0))
    env.step(np.zeros(env.nu))
    assert env.data.xfrc_applied[env.ball_body][0] < -0.5


def test_a_parked_ball_costs_nothing():
    model, data, body, v = _free_ball([100.0, 100.0, BALL_RADIUS])
    air = BallAir(model)
    air.apply(data)
    assert np.allclose(data.xfrc_applied[body], 0.0)
