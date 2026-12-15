"""Display skins (skin + kit): smooth, baggy, clean edges, and no physics change."""
import mujoco
import numpy as np
import pytest

from humanoid_football.human_body import human_body
from humanoid_football.scene import build_model


@pytest.fixture(scope="module")
def model():
    return build_model()


@pytest.fixture(scope="module")
def layers():
    return {layer.name: layer for layer in human_body().layers}


def rendered_skin(model, data, index):
    """Where MuJoCo draws the vertices of one skin right now."""
    scene = mujoco.MjvScene(model, maxgeom=500)
    mujoco.mjv_updateScene(model, data, mujoco.MjvOption(), None,
                           mujoco.MjvCamera(), mujoco.mjtCatBit.mjCAT_ALL, scene)
    start, count = scene.skinvertadr[index], model.skin_vertnum[index]
    return np.asarray(scene.skinvert).reshape(-1, 3)[start:start + count]


def test_skin_and_kit_layers_exist(model, layers):
    assert model.nskin == len(layers)
    assert {"skin", "shirt", "collar", "collar_line", "panels", "cuffs",
            "shorts", "shorts_hem", "socks", "boots", "hair"} == set(layers)


def test_kit_has_five_colours(layers):
    assert len({layer.rgba for layer in layers.values()}) >= 6   # red, green, gold...


def test_collision_shapes_stay_hidden_and_mass_unchanged(model):
    hidden = np.where(model.geom_contype == 2)[0]
    assert len(hidden) >= 17 and np.all(model.geom_group[hidden] == 3)
    pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    assert model.body_subtreemass[pelvis] == pytest.approx(78.0, abs=0.5)


def test_weights_sum_to_one(layers):
    for layer in layers.values():
        assert np.allclose(layer.weights.sum(axis=1), 1.0, atol=1e-6), layer.name


def test_skin_sits_exactly_at_rest_pose(model):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for index in range(model.nskin):
        start, count = model.skin_vertadr[index], model.skin_vertnum[index]
        rest = np.asarray(model.skin_vert).reshape(-1, 3)[start:start + count]
        assert np.abs(rest - rendered_skin(model, data, index)).max() < 1e-4


def test_adult_height(layers):
    assert 1.70 < layers["hair"].verts[:, 2].max() + 0.005 < 1.85


def test_hand_follows_raised_arm(model):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    before = rendered_skin(model, data, 0).copy()
    joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "shoulder_y_l")
    data.qpos[model.jnt_qposadr[joint]] = np.radians(-90)
    mujoco.mj_forward(model, data)
    after = rendered_skin(model, data, 0)
    hand = human_body().layers[0].weights[:, human_body().names.index("hand_l")] > 0.99
    assert after[hand, 2].mean() - before[hand, 2].mean() > 0.3


def test_shorts_are_baggy_and_hem_is_flat(layers):
    shorts, skin = layers["shorts"], layers["skin"]
    low = shorts.verts[:, 2] < shorts.verts[:, 2].min() + 0.01
    assert shorts.verts[low, 2].std() < 0.003                    # clean hem line
    leg = skin.verts[(skin.verts[:, 2] > 0.55) & (skin.verts[:, 2] < 0.65)
                     & (skin.verts[:, 1] > 0)]
    hem = shorts.verts[low & (shorts.verts[:, 1] > 0)]
    assert hem[:, 1].max() - leg[:, 1].max() > 0.015             # wider than the leg


def test_kit_stands_off_the_skin(layers):
    skin = layers["skin"].verts
    for name in ("shirt", "shorts", "socks"):
        shell = layers[name].verts
        nearest = np.min(np.linalg.norm(shell[::25, None] - skin[None, ::10], axis=2),
                         axis=1)
        assert np.median(nearest) > 0.002, name


def test_green_panels_only_on_the_sides(layers):
    """Real kit: red front and red back, green wedge on each side seam."""
    pts = layers["panels"].verts
    cx = human_body().origin["head"][0]
    angle = np.arctan2(pts[:, 1], pts[:, 0] - cx)
    assert np.abs(np.cos(angle)).max() < 0.75         # never at the front or back
    assert (pts[:, 1] > 0).any() and (pts[:, 1] < 0).any()
