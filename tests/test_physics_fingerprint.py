"""Looks must never change the physics: training stages resume each other.

If this fails after a visual change, the change touched physics (shapes, mass,
joints, motors). Only update the stored fingerprint on purpose, then retrain.
"""
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from humanoid_football.scene import build_model

STORED = Path(__file__).with_name("physics_fingerprint.json")


def fingerprint():
    m = build_model()
    solid = np.where((m.geom_contype != 0) | (m.geom_conaffinity != 0))[0]
    parts = [m.opt.timestep, m.nbody, m.body_pos, m.body_quat, m.body_mass,
             m.body_inertia, m.jnt_range, m.jnt_axis, m.jnt_pos, m.dof_damping,
             m.dof_armature, m.actuator_gainprm, m.actuator_biasprm,
             m.actuator_forcerange, m.actuator_ctrlrange, m.geom_type[solid],
             m.geom_size[solid], m.geom_pos[solid], m.geom_quat[solid],
             m.geom_friction[solid], m.geom_contype[solid],
             m.geom_conaffinity[solid]]
    pairs = [(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, a),
              mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, b))
             for a, b in zip(m.pair_geom1, m.pair_geom2, strict=True)]
    digest = hashlib.sha256(repr(pairs).encode())
    for part in parts:
        digest.update(np.round(np.asarray(part, dtype=float), 6).tobytes())
    return digest.hexdigest()


def test_physics_is_unchanged():
    assert fingerprint() == json.loads(STORED.read_text())["sha256"]
