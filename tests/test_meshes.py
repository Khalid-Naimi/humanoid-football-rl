"""Human-look meshes: visual only, must not change physics."""
import mujoco
import numpy as np
import pytest

from humanoid_football import body_mesh
from humanoid_football.scene import build_model


@pytest.fixture(scope="module")
def model():
    return build_model()


def visual_geoms(model):
    return np.where(model.geom_group == 1)[0]


def test_many_visual_parts_exist(model):
    assert len(visual_geoms(model)) >= 20


def test_visual_parts_do_not_collide_or_weigh(model):
    ids = visual_geoms(model)
    assert np.all(model.geom_contype[ids] == 0)
    assert np.all(model.geom_conaffinity[ids] == 0)


def test_total_mass_unchanged_by_meshes(model):
    pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    assert model.body_subtreemass[pelvis] == pytest.approx(78.0, abs=0.5)


def test_collision_shapes_are_hidden(model):
    hidden = np.where(model.geom_contype == 2)[0]
    assert len(hidden) >= 18 and np.all(model.geom_group[hidden] == 3)


def test_visual_body_fits_adult_size(model):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    top = 0.0
    for gid in visual_geoms(model):
        verts = model.mesh_vert[model.mesh_vertadr[model.geom_dataid[gid]]:
                                model.mesh_vertadr[model.geom_dataid[gid]]
                                + model.mesh_vertnum[model.geom_dataid[gid]]]
        world = verts @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid]
        top = max(top, world[:, 2].max())
    assert 1.70 < top < 1.82


def test_mirror_flips_left_to_right():
    mesh = body_mesh.loft([(0, 0.05, 0.05, 0, 0.02), (-0.3, 0.04, 0.04, 0, 0.02)])
    mirrored = body_mesh.mirror_y(mesh)
    assert np.allclose(mirrored.verts[:, 1], -mesh.verts[:, 1])
    assert body_mesh.volume(mirrored) > 0 and body_mesh.volume(mesh) > 0


def test_stl_bytes_have_expected_size():
    mesh = body_mesh.ellipsoid((0, 0, 0), (0.1, 0.1, 0.1))
    data = body_mesh.to_stl(mesh)
    assert len(data) == 84 + 50 * len(mesh.faces)
