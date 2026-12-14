"""Real human mesh (MakeHuman, CC0): fit to the robot, and no clipping."""
import mujoco
import numpy as np
import pytest

from humanoid_football.human_body import human_body
from humanoid_football.scene import build_model

SIDES = ("l", "r")


@pytest.fixture(scope="module")
def body():
    return human_body()


@pytest.fixture(scope="module")
def model():
    return build_model()


def dist(body, a, b):
    return float(np.linalg.norm(body.origin[a] - body.origin[b]))


def test_adult_proportions(body):
    assert 0.85 < body.origin["pelvis"][2] < 1.0           # hip height
    for s in SIDES:
        assert 0.38 < dist(body, f"thigh_{s}", f"shank_{s}") < 0.48
        assert 0.34 < dist(body, f"shank_{s}", f"foot_{s}") < 0.46
        assert 0.20 < dist(body, f"upper_arm_{s}", f"forearm_{s}") < 0.36
    width = abs(body.origin["upper_arm_l"][1] - body.origin["upper_arm_r"][1])
    assert 0.30 < width < 0.45                              # shoulder width


def test_legs_and_arms_are_symmetric(body):
    for part in ("thigh", "shank", "foot", "upper_arm", "forearm", "hand"):
        left, right = body.origin[f"{part}_l"], body.origin[f"{part}_r"]
        assert left[1] == pytest.approx(-right[1], abs=0.02)
        assert left[2] == pytest.approx(right[2], abs=0.02)


def test_every_segment_has_a_dense_mesh(body):
    for seg, parts in body.parts.items():
        assert sum(len(m.faces) for m, _ in parts.values()) > 40, seg


def test_clothes_and_skin_colours_present(body):
    colours = {rgba for parts in body.parts.values() for _, rgba in parts.values()}
    assert len(colours) >= 5          # skin, shirt, shorts, boots, hair


def contacts_between_robot_parts(model, data):
    pairs = []
    for c in data.contact[:data.ncon]:
        g1, g2 = c.geom1, c.geom2
        if model.geom_contype[g1] == 2 and model.geom_contype[g2] == 2:
            pairs.append((g1, g2, c.dist))
    return pairs


def test_no_self_contact_standing_still(model):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert contacts_between_robot_parts(model, data) == []


@pytest.mark.parametrize("side,joint,target", [
    ("l", "shoulder_x_l", -2.0), ("r", "shoulder_x_r", 2.0)])
def test_arm_cannot_go_through_torso(model, side, joint, target):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, joint)
    data.ctrl[aid] = np.clip(target, *model.actuator_ctrlrange[aid])
    deepest = 0.0
    for _ in range(300):
        mujoco.mj_step(model, data)
        pairs = contacts_between_robot_parts(model, data)
        deepest = min([deepest] + [d for _, _, d in pairs])
    assert deepest > -0.03, "arm sank more than 3 cm into the body"


def test_body_is_male_shaped(body):
    """Men: shoulders clearly wider than hips, no chest bulge."""
    shoulders = abs(body.origin["upper_arm_l"][1] - body.origin["upper_arm_r"][1])
    hips = abs(body.origin["thigh_l"][1] - body.origin["thigh_r"][1])
    assert shoulders / hips > 1.6
    assert shoulders > 0.37
