"""Pitch, goal and ball checks."""
import mujoco
import pytest

from humanoid_football.scene import (GOAL_HEIGHT, GOAL_WIDTH, ball_in_goal,
                                     build_model)


def geom(model, name):
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert gid >= 0, name
    return gid


@pytest.fixture(scope="module")
def model():
    return build_model(pitch_length=30.0, pitch_width=20.0)


def test_ball_is_regulation_size(model):
    gid = geom(model, "ball")
    assert model.geom_size[gid][0] == pytest.approx(0.11, abs=0.005)
    assert model.body_mass[model.geom_bodyid[gid]] == pytest.approx(0.43, abs=0.05)


def test_goal_is_regulation_size(model):
    post = model.geom_pos[geom(model, "goal_east_post_n")]
    other = model.geom_pos[geom(model, "goal_east_post_s")]
    assert post[1] - other[1] == pytest.approx(GOAL_WIDTH, abs=0.05)
    bar = model.geom_pos[geom(model, "goal_east_crossbar")]
    assert bar[2] == pytest.approx(GOAL_HEIGHT, abs=0.1)


def test_pitch_size_follows_arguments(model):
    assert model.geom_pos[geom(model, "touchline_n")][1] == pytest.approx(10.0)
    assert model.geom_pos[geom(model, "goalline_east")][0] == pytest.approx(15.0)


@pytest.mark.parametrize("pos,expected", [
    ((15.5, 0.0, 0.2), 1), ((-15.5, 1.0, 0.2), -1),
    ((10.0, 0.0, 0.2), 0), ((15.5, 5.0, 0.2), 0), ((15.5, 0.0, 3.0), 0)])
def test_ball_in_goal(pos, expected):
    assert ball_in_goal(pos, 30.0) == expected


@pytest.mark.parametrize("pos,expected", [
    ((0.0, 0.0, 0.11), False), ((14.9, 9.9, 0.11), False),
    ((0.0, 10.2, 0.11), True), ((-15.3, 8.0, 0.11), True),
    ((15.5, 0.0, 0.11), False),       # inside goal mouth is a goal, not out
    ((15.5, 6.0, 0.11), True)])
def test_ball_out_of_bounds(pos, expected):
    from humanoid_football.scene import ball_out
    assert ball_out(pos, 30.0, 20.0) == expected
