"""The kit on the skinned body: Morocco 2026 home (PUMA) shirt, shorts, socks.

Photo reference: red shirt, round collar, green side panels and cuffs.
Colours only: no crest, maker or sponsor logos. Display only, no physics.
"""
import numpy as np

from humanoid_football.human_skin import (Cut, Layer, Piece, Source, along,
                                          cloth_layer, plane, ramp, skin_layer,
                                          subdivide)

RED, GREEN, GOLD = "0.70 0.08 0.11 1", "0.04 0.40 0.22 1", "0.93 0.76 0.20 1"
CREAM = "0.84 0.76 0.56 1"                     # embroidered collar and cuff bands
SKIN, BLACK = "0.87 0.67 0.52 1", "0.12 0.12 0.14 1"
HAIR = "0.15 0.10 0.07 1"
SHIRT, SHORTS, SOCKS = RED, RED, RED            # change here to try another kit
TRIM = 0.004                                    # trim sits this far above the cloth
SLEEVE, HEM_ABOVE_KNEE = 0.13, 0.15
SHIRT_HEM_BELOW_HIP, SOCK_TOP_BELOW_KNEE, BOOT_TOP_ABOVE_ANKLE = 0.045, 0.05, 0.04
PANEL_HALF_WIDTH, ARMPIT_BELOW_SHOULDER = 0.118, 0.11
TRUNK = ("torso", "pelvis", "thigh_l", "thigh_r")
ANGLES, BIN = 48, 0.01                          # drape table: angle bins, metres


# ---- arms ----------------------------------------------------------------------
def arm_axis(ctx, side):
    origin, tip = ctx["arm_origin"][side], ctx["arm_tip"][side]
    return origin, (tip - origin) / np.linalg.norm(tip - origin)


def sleeve_progress(src, idx, ctx):
    """0 at the shoulder, 1 at the sleeve hem (0 for non-arm points)."""
    out = np.zeros(len(idx))
    for side in ("l", "r"):
        mine = src.vseg[idx] == f"upper_arm_{side}"
        origin, axis = arm_axis(ctx, side)
        out[mine] = ramp((src.posed[idx[mine]] - origin) @ axis, 0.0, SLEEVE)
    return out


def sleeve_pieces(ctx, end, start=None):
    """One sleeve (or band, with `start`) per arm; metres down the arm."""
    pieces = []
    for side in ("l", "r"):
        origin, axis = arm_axis(ctx, side)
        base = origin @ axis
        cuts = [plane(-axis, -(base + end))]
        if start is not None:
            cuts.append(plane(axis, base + start))
        pieces.append(Piece((f"upper_arm_{side}",), cuts))
    return pieces


# ---- neckline ------------------------------------------------------------------
def neck_angle(points, ctx):
    x = points[:, 0] - ctx["neck_x"]
    return np.arctan2(points[:, 1], x), np.hypot(x, points[:, 1])


def loop_height(angle, ctx):
    """Collar line: low at the front, a bit lower at the back, high at the sides."""
    depth = 0.020 + 0.035 * np.cos(angle) ** 2 + 0.015 * np.maximum(np.cos(angle), 0)
    return ctx["neck_z"] - depth


def collar_cut(ctx):
    """Round neckline: a cone around the neck. Skin above it, shirt below."""
    def inside(p):
        angle, radius = neck_angle(p, ctx)
        cone = loop_height(angle, ctx) + 0.8 * (radius - 0.065)
        return np.where(p[:, 2] < ctx["neck_z"] - 0.17, 1.0, cone - p[:, 2])
    return Cut(inside)


def circular_smooth(values, rounds=6):
    for _ in range(rounds):
        values = (np.roll(values, 1, axis=0) + 2 * values + np.roll(values, -1, axis=0)) / 4
    return values


def collar_loop(shirt, ctx, count=72):
    """Points of the shirt's neckline, one per angle, smoothed."""
    angle, radius = neck_angle(shirt.verts, ctx)
    near = (radius < 0.14) & (np.abs(shirt.verts[:, 2] - loop_height(angle, ctx)
                                      - 0.8 * (radius - 0.065)) < 0.012)
    which = ((angle[near] + np.pi) / (2 * np.pi) * count).astype(int) % count
    points = shirt.verts[near]
    have = [k for k in range(count) if (which == k).any()]
    mean = np.array([points[which == k].mean(axis=0) for k in have])
    out = np.stack([np.interp(np.arange(count), have, mean[:, c], period=count)
                    for c in range(3)], axis=1)
    return circular_smooth(out)


def tube_layer(name, rgba, loop, ctx, shirt, radius=0.0105, sides=8, out_by=0.0):
    """A rolled collar: closed tube along the loop, bound like the nearest cloth."""
    centre = np.array([ctx["neck_x"], 0.0, 0.0])
    out = loop - centre
    out[:, 2] = 0.0
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    phi = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    rings = [pt + (0.003 + out_by) * h
             + radius * (np.cos(f) * h + np.sin(f) * np.array([0, 0, 1.0]))
             for pt, h in zip(loop, out, strict=True) for f in phi]
    verts = np.array(rings).reshape(len(loop), sides, 3)
    index = np.arange(len(loop) * sides).reshape(len(loop), sides)
    a, b = index, np.roll(index, -1, axis=0)
    c, d = np.roll(index, -1, axis=1), np.roll(np.roll(index, -1, axis=0), -1, axis=1)
    tris = np.concatenate([np.stack([a, b, d], -1).reshape(-1, 3),
                           np.stack([a, d, c], -1).reshape(-1, 3)])
    flat = verts.reshape(-1, 3)
    middle = np.repeat(loop + (0.003 + out_by) * out, sides, axis=0)
    face_mid = flat[tris].mean(axis=1) - middle[tris[:, 0]]
    normal = np.cross(flat[tris[:, 1]] - flat[tris[:, 0]], flat[tris[:, 2]] - flat[tris[:, 0]])
    flip = np.einsum("ij,ij->i", normal, face_mid) < 0
    tris[flip] = tris[flip][:, ::-1]
    nearest = np.argmin(((flat[:, None] - shirt.verts[None, ::3]) ** 2).sum(-1), axis=1) * 3
    return Layer(name, rgba, flat, tris, shirt.weights[nearest])


# ---- a jersey that hangs instead of hugging -----------------------------------
class Drape:
    """Loose jersey body: at each angle, the shirt keeps the widest radius of
    the chest above it, so it hangs straight instead of following the waist."""

    def __init__(self, src, ctx, hem):
        self.cx, self.hem = ctx["neck_x"], hem
        self.chest = ctx["arm_origin"]["l"][2] - ARMPIT_BELOW_SHOULDER
        self.low = hem - 0.04
        self.bins = int(np.ceil((self.chest - self.low) / BIN)) + 1
        mine = np.isin(src.vseg, TRUNK) & (src.posed[:, 2] > self.low) \
            & (src.posed[:, 2] <= self.chest)
        angle, radius = self.polar(src.posed[mine])
        table = np.zeros((ANGLES, self.bins))
        np.maximum.at(table, (self.angle_bin(angle), self.height_bin(src.posed[mine, 2])),
                      radius)
        table = np.maximum.reduce([table, np.roll(table, 1, 0), np.roll(table, -1, 0)])
        table = np.maximum.accumulate(table[:, ::-1], axis=1)[:, ::-1]
        table = circular_smooth(table)
        for _ in range(4):                                   # soften across heights
            table[:, 1:-1] = (table[:, :-2] + 2 * table[:, 1:-1] + table[:, 2:]) / 4
        self.table = table

    def polar(self, points):
        return np.arctan2(points[:, 1], points[:, 0] - self.cx), \
            np.hypot(points[:, 0] - self.cx, points[:, 1])

    def angle_bin(self, angle):
        return ((angle + np.pi) / (2 * np.pi) * ANGLES).astype(int) % ANGLES

    def height_bin(self, z):
        return np.clip(((z - self.low) / BIN).astype(int), 0, self.bins - 1)

    def displacement(self, src, idx, extra, chest_thickness=0.020):
        """Horizontal move that puts the shell on the hanging surface."""
        points = src.posed[idx]
        angle, radius = self.polar(points)
        hang = self.table[self.angle_bin(angle), self.height_bin(points[:, 2])]
        flare = 0.012 + 0.016 * ramp(self.chest - points[:, 2], 0.0, self.chest - self.hem)
        loose = np.maximum(radius + chest_thickness, hang + flare) + extra
        weight = ramp(self.chest + 0.06 - points[:, 2], 0.0, 0.22)
        target = (1 - weight) * (radius + chest_thickness + extra) + weight * loose
        direction = np.stack([np.cos(angle), np.sin(angle), np.zeros(len(angle))], 1)
        return direction * (target - radius)[:, None]


def shirt_push(src, ctx, drape, extra=0.0):
    """Shell displacement: hanging drape on the trunk, loose tube on the sleeves."""
    def push(s, idx):
        out = along(lambda _s, i: 0.014 + 0.014 * sleeve_progress(s, i, ctx) + extra,
                    0.7)(s, idx)
        trunk = np.isin(s.vseg[idx], TRUNK)
        out[trunk] = drape.displacement(s, idx[trunk], extra)
        return out
    return push


def panel_pieces(ctx, hem):
    """Green side panels: a wedge on each side seam, pointed at the armpit and
    wider towards the hem. Nothing on the front or the back."""
    armpit = ctx["arm_origin"]["l"][2] - ARMPIT_BELOW_SHOULDER

    def inside(p):
        angle, _ = neck_angle(p, ctx)
        wide = 0.24 + 0.32 * ramp(armpit - p[:, 2], 0.0, armpit - hem)
        return wide - np.abs(np.cos(angle))              # >= 0 near the sides
    return [Piece(TRUNK, [Cut(inside), plane((0, 0, -1), -armpit),
                          plane((0, 0, 1), hem)])]


def shirt_layers(src, ctx):
    hem = ctx["hip_z"] - SHIRT_HEM_BELOW_HIP
    drape = Drape(src, ctx, hem)
    cloth = [Piece(TRUNK, [collar_cut(ctx), plane((0, 0, 1), hem)])] \
        + sleeve_pieces(ctx, SLEEVE)
    shirt = cloth_layer(src, "shirt", SHIRT, cloth, shirt_push(src, ctx, drape))
    lifted = shirt_push(src, ctx, drape, TRIM)
    loop = collar_loop(shirt, ctx)
    return [shirt,
            tube_layer("collar", CREAM, loop, ctx, shirt),
            tube_layer("collar_line", GREEN, loop, ctx, shirt, radius=0.0042,
                       sides=6, out_by=0.0095),
            cloth_layer(src, "panels", GREEN, panel_pieces(ctx, hem), lifted),
            cloth_layer(src, "cuffs", CREAM, sleeve_pieces(ctx, SLEEVE, SLEEVE - 0.045),
                        lifted)]


# ---- shorts, socks, boots, hair ---------------------------------------------
def shorts_layers(src, ctx):
    top = ctx["hip_z"] + 0.08
    hem = ctx["knee_z"] + HEM_ABOVE_KNEE
    cloth = [Piece(TRUNK, [plane((0, 0, 1), hem), plane((0, 0, -1), -top, slide=False)])]
    stripe = [Piece(TRUNK[2:], [plane((0, 0, 1), hem), plane((0, 0, -1), -(hem + 0.04))])]

    def thickness(s, idx):
        flare = ramp(top - s.posed[idx, 2], 0.0, top - hem)
        side = np.where(np.char.endswith(s.vseg[idx].astype(str), "_l"), 1.0, -1.0)
        inward = np.clip(-side * s.normals[idx, 1], 0.0, 1.0)     # towards the other leg
        legs = np.char.startswith(s.vseg[idx].astype(str), "thigh")
        wide = (0.010 + 0.016 * flare ** 1.2) * np.where(legs, 1 - 0.6 * inward, 1.0)
        return np.where(legs, wide, 0.008 + 0.01 * flare)
    return [cloth_layer(src, "shorts", SHORTS, cloth, along(thickness, 0.85)),
            cloth_layer(src, "shorts_hem", GOLD, stripe,
                        along(lambda s, i: thickness(s, i) + TRIM, 0.85))]


def socks_layer(src, ctx):
    bottom = ctx["ankle_z"] + BOOT_TOP_ABOVE_ANKLE
    top = ctx["knee_z"] - SOCK_TOP_BELOW_KNEE
    segs = ("shank_l", "shank_r", "foot_l", "foot_r")
    cloth = [Piece(segs, [plane((0, 0, 1), bottom), plane((0, 0, -1), -top)])]
    return cloth_layer(src, "socks", SOCKS, cloth,
                       along(lambda s, i: np.full(len(i), 0.004), 0.85))


def boots_layer(src, ctx):
    top = ctx["ankle_z"] + BOOT_TOP_ABOVE_ANKLE
    pieces = [Piece(("foot_l", "foot_r", "toe_l", "toe_r", "shank_l", "shank_r"),
                    [plane((0, 0, -1), -top)])]
    return cloth_layer(src, "boots", BLACK, pieces,
                       along(lambda s, i: np.full(len(i), 0.007)))


def hair_layer(src, ctx):
    slope = np.array([-0.45, 0.0, 1.0])                  # hairline higher at the front
    level = (ctx["head_top"] - 0.075) * slope[2] + slope[0] * ctx["neck_x"]
    pieces = [Piece(("head",), [plane(slope, level / np.linalg.norm(slope))])]
    return cloth_layer(src, "hair", HAIR, pieces,
                       along(lambda s, i: np.full(len(i), 0.008)))


def build_layers(src: Source, ctx):
    """All display layers, lowest first."""
    fine = subdivide(src)
    return [skin_layer(src, SKIN), *shirt_layers(fine, ctx), *shorts_layers(fine, ctx),
            socks_layer(fine, ctx), boots_layer(fine, ctx), hair_layer(fine, ctx)]
