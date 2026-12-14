"""MuJoCo <skin> XML for the display layers (see human_skin.py)."""
import mujoco
import numpy as np

from humanoid_football.human_body import human_body


def numbers(values, digits=5):
    return " ".join(f"{v:.{digits}f}" for v in np.ravel(values))


def quat_of(matrix):
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.asarray(matrix, dtype=float).ravel())
    return quat


def bone_xml(body, name, column, weights, clearance):
    """One bone: the robot body that drives these vertices."""
    ids = np.nonzero(weights[:, column] > 1e-4)[0]
    if not len(ids):
        return ""
    pos = body.origin[name] + np.array([0.0, 0.0, clearance])
    return (f'<bone body="{name}" bindpos="{numbers(pos)}" '
            f'bindquat="{numbers(quat_of(body.frame[name]), 6)}" '
            f'vertid="{" ".join(map(str, ids))}" '
            f'vertweight="{numbers(weights[ids, column], 4)}"/>')


def skin_xml(clearance):
    """<deformable> block: every layer bends with the robot's bodies."""
    body = human_body()
    shift = np.array([0.0, 0.0, clearance])
    skins = []
    for layer in body.layers:
        bones = "\n".join(bone_xml(body, name, i, layer.weights, clearance)
                          for i, name in enumerate(body.names))
        skins.append(f'<skin name="{layer.name}" rgba="{layer.rgba}" '
                     f'vertex="{numbers(layer.verts + shift)}" '
                     f'face="{" ".join(map(str, layer.tris.ravel()))}">\n'
                     f'{bones}\n</skin>')
    return "<deformable>\n" + "\n".join(skins) + "\n</deformable>"
