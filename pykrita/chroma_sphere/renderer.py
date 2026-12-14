"""Pure-numpy renderer for Chroma Sphere: ray-marched SDF shapes under a
physically-flavoured light rig. No Qt/Krita imports so it can be tested alone.

All colours in `params` are "#rrggbb" sRGB strings; shading happens in linear light.
"""

import math
import numpy as np

SHAPES = ("sphere", "egg", "cube", "cylinder", "torus")

LIGHT_COUNT = 4
# Per-light settings, stored flat as "l<n>_<field>" (n = 1..4) so they persist and interpolate like any param.
#   on, color, power, az (deg; 0 = behind the subject, +90 = right, 180 = from the camera),
#   el (deg above horizon), shadow (cast shadow softness: 0 = no shadow, higher = sharper),
#   spec (specular amount), rim (edge highlight amount)
LIGHT_DEFAULTS = (
    {
        "name": "Key",
        "on": True,
        "color": "#fff4e0",
        "power": 1.15,
        "az": 125.0,
        "el": 48.0,
        "shadow": 6.0,
        "spec": 1.0,
        "rim": 0.0,
    },
    {
        "name": "Rim",
        "on": True,
        "color": "#cfe4ff",
        "power": 0.45,
        "az": -25.0,
        "el": 35.0,
        "shadow": 0.0,
        "spec": 0.5,
        "rim": 1.0,
    },
    {
        "name": "Top",
        "on": False,
        "color": "#cfe0ff",
        "power": 0.5,
        "az": 0.0,
        "el": 88.0,
        "shadow": 4.0,
        "spec": 0.3,
        "rim": 0.0,
    },
    {
        "name": "Bottom",
        "on": False,
        "color": "#ff8a3a",
        "power": 0.6,
        "az": 180.0,
        "el": -55.0,
        "shadow": 0.0,
        "spec": 0.2,
        "rim": 0.0,
    },
)
LIGHT_FIELDS = ("on", "color", "power", "az", "el", "shadow", "spec", "rim")
LIGHT_RANGES = {
    "power": (0, 3),
    "az": (-180, 180),
    "el": (-90, 90),
    "shadow": (0, 24),
    "spec": (0, 1.5),
    "rim": (0, 2),
}


def lkey(n, field):
    return "l%d_%s" % (n, field)


DEFAULTS = {
    "shape": "sphere",
    "sky_top": "#1e78ff",
    "sky_horizon": "#a8d8ff",
    "ground": "#7fc46a",
    "ambient": 0.40,  # sky/ground fill strength
    "specular": 0.45,
    "roughness": 0.35,
    "wrap": 0.15,  # soft diffuse wrap (skin/clay feel)
    "sss": 0.25,  # saturated glow along the terminator
    "exposure": 1.0,
    "fog": 0.0,
    "reflect": 0.0,
    "toon": 0.0,
    "toon_bands": 2,  # tones the toon shader splits the light into (2 = lit / shadow)
    "ao": 1.0,  # ambient occlusion strength (0 = off)
    "aa": True,  # 2x2 supersampled anti-aliasing (GPU path)
    "gi": False,  # global illumination: progressive path tracing when idle (GPU path)
    "flat": False,  # albedo view: unlit flat colours
}
for _n, _light in enumerate(LIGHT_DEFAULTS, 1):
    DEFAULTS.update({lkey(_n, f): _light[f] for f in LIGHT_FIELDS})

# (min, max) used by the UI and for clamping.
RANGES = {
    "ambient": (0, 1.5),
    "specular": (0, 1.5),
    "roughness": (0.05, 1),
    "wrap": (0, 1),
    "sss": (0, 1),
    "exposure": (0.3, 2.5),
    "ao": (0, 2),
    "fog": (0, 1),
    "reflect": (0, 1),
    "toon": (0, 1),
    "toon_bands": (2, 6),
}
for _n in range(1, LIGHT_COUNT + 1):
    RANGES.update({lkey(_n, f): r for f, r in LIGHT_RANGES.items()})


CAM_POS = np.array([0.0, 1.5, -6.2])
CAM_TARGET = np.array([0.0, 0.95, 0.0])
TAN_HALF_FOV = math.tan(math.radians(15.0))

# (center, scale, yaw degrees) -- main object first (depth fog starts just behind it). y = scale so shapes rest on y=0.
OBJECTS = (
    ((-0.6, 1.0, 0.0), 1.0, 0.0),  # main subject: in front of the depth fog
    ((3.0, 1.0, 9.0), 1.0, 0.0),  # far object: inside the fog
)


def hex_to_linear(h):
    h = h.lstrip("#")
    c = np.array([int(h[i : i + 2], 16) for i in (0, 2, 4)], dtype=np.float64) / 255.0
    return srgb_to_linear(c)


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def light_dir(azimuth, elevation):
    az, el = math.radians(azimuth), math.radians(elevation)
    return np.array(
        [math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)]
    )


def _norm(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _camera():
    fwd = CAM_TARGET - CAM_POS
    fwd /= np.linalg.norm(fwd)
    right = np.cross([0, 1, 0], fwd)
    right /= np.linalg.norm(right)
    up = np.cross(fwd, right)
    return fwd, right, up


# ---------------------------------------------------------------- shapes (unit size, rest on y=-1)
def _sphere(q):
    return np.linalg.norm(q, axis=1) - 1.0


def _egg(q):
    return (np.linalg.norm(q / np.array([0.8, 1.0, 0.8]), axis=1) - 1.0) * 0.8


def _cube(q):
    b = np.abs(q) - 0.8
    return np.linalg.norm(np.maximum(b, 0), axis=1) + np.minimum(b.max(axis=1), 0) - 0.2


def _cylinder(q):
    dx = np.linalg.norm(q[:, [0, 2]], axis=1) - 0.75
    dy = np.abs(q[:, 1]) - 0.85
    return (
        np.minimum(np.maximum(dx, dy), 0)
        + np.hypot(np.maximum(dx, 0), np.maximum(dy, 0))
        - 0.15
    )


def _torus(q):
    return np.hypot(np.linalg.norm(q[:, :2], axis=1) - 0.68, q[:, 2]) - 0.32


_SHAPE_FN = {
    "sphere": _sphere,
    "egg": _egg,
    "cube": _cube,
    "cylinder": _cylinder,
    "torus": _torus,
}
_SHAPE_YAW = {"cube": 30.0, "torus": 35.0}


def _yaw_matrix(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


class _Scene:
    def __init__(self, shape, scale_cache=None):
        self.fn = _SHAPE_FN.get(shape, _sphere)
        yaw = _SHAPE_YAW.get(shape, 0.0)
        self.objs = [
            (np.array(c), s, _yaw_matrix(yaw + extra)) for c, s, extra in OBJECTS
        ]

    def objects(self, p):
        d = np.full(len(p), 1e9)
        for c, s, rot in self.objs:
            d = np.minimum(d, self.fn(((p - c) / s) @ rot) * s)
        return d

    def all(self, p):
        return np.minimum(self.objects(p), p[:, 1])

    def normal(self, p):
        e = 1e-3
        k = ((1, -1, -1), (-1, -1, 1), (-1, 1, -1), (1, 1, 1))
        n = sum(np.array(v) * self.objects(p + np.array(v) * e)[:, None] for v in k)
        return _norm(n)

    def soft_shadow(self, p, l, k):
        res = np.ones(len(p))
        t = np.full(len(p), 0.03)
        for _ in range(24):
            h = self.objects(p + l * t[:, None])
            res = np.minimum(res, k * h / t)
            t = t + np.clip(h, 0.03, 0.6)
        return np.clip(res, 0.0, 1.0)

    def ao(self, p, n):
        occ = np.zeros(len(p))
        for i, h in enumerate((0.05, 0.15, 0.3, 0.55), 1):
            occ += (h - self.all(p + n * h)) / (2.0**i)
        return np.clip(1.0 - 1.4 * occ, 0.0, 1.0)


def _raymarch(scene, o, d, tground):
    """Returns t per ray for object hits (inf where none). Rays are marched only inside bounding spheres."""
    n = len(d)
    t_hit = np.full(n, np.inf)
    t_in = np.full(n, np.inf)
    for c, s, _ in scene.objs:
        oc = o - c
        b = d @ oc
        disc = b * b - (oc @ oc - (1.45 * s) ** 2)
        ok = disc > 0
        t0 = np.where(ok, -b - np.sqrt(np.where(ok, disc, 0)), np.inf)
        t_in = np.minimum(t_in, np.where(t0 > 0, t0, np.where(ok, 0.0, np.inf)))
    idx = np.nonzero(np.isfinite(t_in))[0]
    t = t_in[idx]
    for _ in range(64):
        if len(idx) == 0:
            break
        dist = scene.objects(o + d[idx] * t[:, None])
        hit = dist < 0.0015 * np.maximum(t, 1.0)
        t_hit[idx[hit]] = t[hit]
        t = t + dist
        keep = ~hit & (t < tground[idx]) & (t < 40.0)
        idx, t = idx[keep], t[keep]
    return t_hit


def render(params, width, height, albedo_hex):
    """Render the scene and return an (H, W, 3) uint8 sRGB array. `albedo_hex` is the picked colour."""
    p = {**DEFAULTS, **params}
    p.update(
        azimuth=p["l1_az"],
        elevation=p["l1_el"],
        light_color=p["l1_color"],
        intensity=p["l1_power"] * p["l1_on"],
        rim_color=p["l2_color"],
        rim=p["l2_power"] * p["l2_on"],
        shadow_softness=max(p["l1_shadow"], 1.0),
    )
    scene = _Scene(p["shape"])
    fwd, right, up = _camera()
    xs = (np.arange(width) + 0.5) / width * 2 - 1
    ys = 1 - (np.arange(height) + 0.5) / height * 2
    u, v = np.meshgrid(xs, ys)
    aspect = width / height
    d = _norm(
        fwd
        + right * (u * aspect * TAN_HALF_FOV)[..., None]
        + up * (v * TAN_HALF_FOV)[..., None]
    ).reshape(-1, 3)
    o = CAM_POS

    L = light_dir(p["azimuth"], p["elevation"])
    sun = hex_to_linear(p["light_color"]) * p["intensity"]
    sky_top, sky_hor = hex_to_linear(p["sky_top"]), hex_to_linear(p["sky_horizon"])
    gnd = hex_to_linear(p["ground"])
    rim_col = hex_to_linear(p["rim_color"]) * p["rim"]
    albedo_obj = hex_to_linear(albedo_hex)

    # --- sky
    ndl_sky = np.clip(d @ L, 0, 1)
    h = np.clip(d[:, 1], 0, 1)[:, None]
    col = sky_hor + (sky_top - sky_hor) * h**0.55
    col = col + sun * (0.35 * ndl_sky**24 + 6.0 * (ndl_sky > 0.9996))[:, None] * 0.5

    # --- hits
    with np.errstate(divide="ignore", invalid="ignore"):
        tg = np.where(d[:, 1] < -1e-4, -o[1] / d[:, 1], np.inf)
    to = _raymarch(scene, o, d, tg)
    is_obj = np.isfinite(to) & (to < tg)
    is_gnd = np.isfinite(tg) & ~is_obj

    t = np.where(is_obj, to, np.where(is_gnd, tg, 0.0))
    sel = np.nonzero(is_obj | is_gnd)[0]
    if len(sel):
        pos = o + d[sel] * t[sel, None]
        obj = is_obj[sel]
        n = np.tile([0.0, 1.0, 0.0], (len(sel), 1))
        if obj.any():
            pos[obj, 1] = np.maximum(pos[obj, 1], 0)
            n[obj] = scene.normal(pos[obj])
        alb = np.where(obj[:, None], albedo_obj, gnd)
        v_dir = -d[sel]

        shadow = scene.soft_shadow(pos + n * 0.01, L, p["shadow_softness"])
        ao = scene.ao(pos + n * 0.0, n)

        ndl = np.sum(n * L, axis=1)
        w = p["wrap"]
        diff = np.clip((ndl + w) / (1 + w), 0, 1)
        lit = alb * sun * (diff * shadow)[:, None]

        # saturated glow near the terminator
        band = np.exp(-(((ndl - 0.05) / 0.22) ** 2)) * shadow
        lit += (alb**1.6) * sun * (p["sss"] * band)[:, None]

        # hemisphere ambient: sky above, bounced ground light below
        bounce = gnd * (sun * max(L[1], 0) * 0.6 + sky_hor * 0.5)
        hemi = bounce + (sky_hor * 0.4 + sky_top * 0.6 - bounce) * (
            n[:, 1:2] * 0.5 + 0.5
        )
        hemi = bounce + (np.mean([sky_hor, sky_top], axis=0) - bounce) * np.clip(
            n[:, 1:2] * 0.5 + 0.5, 0, 1
        )
        lit += alb * hemi * p["ambient"] * ao[:, None]

        # rim light from behind the subject, strongest at grazing angles
        rl = _norm(np.array([-L[0], 0.35, 0.8]))
        ndv = np.clip(np.sum(n * v_dir, axis=1), 0, 1)
        rim = (1 - ndv) ** 2.5 * np.clip(n @ rl, 0, 1) * ao
        lit += (alb * 0.5 + 0.5) * rim_col * rim[:, None] * obj[:, None]

        # specular (objects only): blinn-phong with fresnel
        hv = _norm(L + v_dir)
        shin = max(2.0 / max(p["roughness"], 0.05) ** 2 - 2.0, 2.0)
        fres = 0.04 + 0.96 * (1 - np.clip(np.sum(hv * v_dir, axis=1), 0, 1)) ** 5
        spec = (
            np.clip(np.sum(n * hv, axis=1), 0, 1) ** shin
            * (shin + 8)
            / 25.0
            * fres
            * (ndl > 0)
            * shadow
        )
        lit += sun * (spec * p["specular"] * 4 * obj)[:, None]

        # aerial fade of ground toward the horizon
        fade = np.where(obj, 0.0, 1 - np.exp(-t[sel] * 0.035))[:, None]
        col[sel] = lit * (1 - fade) + sky_hor * fade

    col = col * p["exposure"]
    col = np.where(col > 0.8, 0.8 + 0.2 * np.tanh((col - 0.8) / 0.2), col)
    out = linear_to_srgb(col).reshape(height, width, 3)
    out = out + (np.random.default_rng(1).random(out.shape) - 0.5) / 255.0
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)
