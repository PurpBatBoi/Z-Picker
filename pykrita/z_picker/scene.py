"""The scene Z-Picker draws: shapes, light rig, camera and every adjustable parameter with its
default and range. Pure Python (no Qt/Krita imports); the shaders in shaders/ do the rendering.

All colours in `params` are "#rrggbb" sRGB strings; shading happens in linear light.
"""

import math

SHAPES = (
    "sphere",
    "egg",
    "cube",
    "cylinder",
    "torus",
    "pyramid",
    "planes_head",
    "wolf_head",
)
SHAPE_LABELS = {
    "planes_head": "Planes of the Head",
    "wolf_head": "Wolf Head",
}  # others: capitalised
# Mesh shapes: signed distance grids in meshes/, baked from models by tools/bake_mesh_sdf.py.
MESH_SHAPES = {"planes_head": "planes_head.npz", "wolf_head": "wolf_head.npz"}

LIGHT_COUNT = 4
# Per-light settings, stored flat as "l<n>_<field>" (n = 1..4) so they persist and interpolate like any param.
#   on, color, power, az (deg; 0 = behind the subject, +90 = right, 180 = from the camera),
#   el (deg above horizon), shadow (cast shadow softness: 0 = no shadow, higher = sharper),
#   size (angular radius of the light in deg; global illumination uses it instead of shadow:
#   0 = hard shadow, larger = softer), spec (specular amount), rim (edge highlight amount)
LIGHT_DEFAULTS = (
    {
        "name": "Key",
        "on": True,
        "color": "#fff4e0",
        "power": 1.15,
        "az": 125.0,
        "el": 48.0,
        "shadow": 6.0,
        "size": 2.5,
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
        "size": 5.0,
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
        "size": 4.0,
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
        "size": 8.0,
        "spec": 0.2,
        "rim": 0.0,
    },
)
LIGHT_FIELDS = ("on", "color", "power", "az", "el", "shadow", "size", "spec", "rim")
LIGHT_RANGES = {
    "power": (0, 3),
    "az": (-180, 180),
    "el": (-90, 90),
    "shadow": (0, 24),
    "size": (0, 20),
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
    "sss": 0.25,  # subsurface scattering: share of diffuse light that travels under the surface
    "sss_radius": 0.15,  # how far light travels inside (scene units; the shapes are 2 tall)
    "exposure": 1.0,
    "fog": 0.0,
    "reflect": 0.0,
    "toon": 0.0,
    "toon_bands": 2,  # tones the toon shader splits the light into (2 = lit / shadow)
    "ao": 1.0,  # ambient occlusion strength (0 = off)
    "aa": True,  # 2x2 supersampled anti-aliasing
    "gi": False,  # global illumination: progressive path tracing when idle
    "flat": False,  # albedo view: unlit flat colours
    "faceted": False,  # flat faces instead of smooth shading (models: their triangles)
    "facets": 16,  # built-in shapes' flat faces: cells around the shape (rounded to a multiple of 4)
    "rotation": 0.0,  # degrees the shapes are turned about the vertical axis
    "metallic": 0.0,  # 0 = dielectric (paint, plastic), 1 = metal: reflects in its own colour
    "glass": 0.0,  # transparency: 1 = clear glass tinted by the shape colour
    "ior": 1.5,  # glass index of refraction (water 1.33, glass 1.5, diamond 2.42)
    "glass_density": 1.0,  # how deep the glass colour gets through the shape's full height
    "hdri": "",  # path of a Radiance .hdr environment image; "" = the gradient sky
    "hdri_strength": 1.0,
    "hdri_rotation": 0.0,  # degrees
    "emission": 0.0,  # the shapes glow in their own colour (GI: and light the scene)
    "ground_reflect": 0.0,  # ground plane reflectivity
    "ground_rough": 0.3,  # ground plane roughness (blur of its reflection)
    "tonemap": "soft",  # one of TONEMAPS
    # global illumination only
    "gi_samples": 256,  # samples per pixel before refinement stops
    "gi_bounces": 4,  # light bounces per path
    "gi_clamp": 16.0,  # brightest a single path may be: removes rare bright speckles (fireflies)
    "gi_denoise": 0.5,  # edge-preserving smoothing of the noise while samples add up
    "dof_aperture": 0.0,  # lens radius: 0 = everything sharp
    "dof_focus": 5.3,  # distance from the camera that is in focus (5.3 = front of the main shape)
}
# Tone mapping: "soft" = linear with a gentle highlight roll-off, "agx" = AgX (filmic, keeps
# saturated highlights from skewing hue), "aces" = ACES fitted curve (contrasty, filmic).
TONEMAPS = ("soft", "agx", "aces")
for _n, _light in enumerate(LIGHT_DEFAULTS, 1):
    DEFAULTS.update({lkey(_n, f): _light[f] for f in LIGHT_FIELDS})

# (min, max) used by the UI and for clamping.
RANGES = {
    "ambient": (0, 1.5),
    "specular": (0, 1.5),
    "roughness": (0.05, 1),
    "wrap": (0, 1),
    "sss": (0, 1),
    "sss_radius": (0.01, 1),
    "exposure": (0.3, 2.5),
    "ao": (0, 2),
    "fog": (0, 1),
    "reflect": (0, 1),
    "toon": (0, 1),
    "toon_bands": (2, 6),
    "rotation": (-180, 180),
    "facets": (8, 48),
    "emission": (0, 4),
    "metallic": (0, 1),
    "glass": (0, 1),
    "ior": (1.0, 2.5),
    "glass_density": (0, 4),
    "hdri_strength": (0, 4),
    "hdri_rotation": (-180, 180),
    "gi_denoise": (0, 1),
    "ground_reflect": (0, 1),
    "ground_rough": (0.05, 1),
    "gi_samples": (64, 2048),
    "gi_bounces": (1, 8),
    "gi_clamp": (1, 64),
    "dof_aperture": (0, 0.3),
    "dof_focus": (2, 20),
}
for _n in range(1, LIGHT_COUNT + 1):
    RANGES.update({lkey(_n, f): r for f, r in LIGHT_RANGES.items()})


CAM_POS = (0.0, 1.5, -6.2)
CAM_TARGET = (0.0, 0.95, 0.0)
TAN_HALF_FOV = math.tan(math.radians(15.0))

# (center, scale, yaw degrees) -- main object first (depth fog starts just behind it). y = scale so
# shapes rest on y=0.
OBJECTS = (
    ((-0.6, 1.0, 0.0), 1.0, 0.0),  # main subject: in front of the depth fog
    ((3.0, 1.0, 9.0), 1.0, 0.0),  # far object: inside the fog
)

# The shapes' own yaw in degrees, so their edges catch the light.
_SHAPE_YAW = {"cube": 30.0, "torus": 35.0, "pyramid": 30.0}


def shape_yaw(p):
    """Yaw in degrees the shapes are drawn at: the shape's own angle plus the rotation slider."""
    return _SHAPE_YAW.get(p["shape"], 0.0) + p["rotation"]


def hex_to_linear(h):
    """ "#rrggbb" -> linear RGB tuple."""
    h = h.lstrip("#")
    return tuple(srgb_to_linear(int(h[i : i + 2], 16) / 255.0) for i in (0, 2, 4))


def srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def light_dir(azimuth, elevation):
    """Unit vector toward a light at `azimuth` / `elevation` degrees."""
    az, el = math.radians(azimuth), math.radians(elevation)
    return (math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el))


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _unit(v):
    n = math.hypot(*v)
    return tuple(x / n for x in v)


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def camera():
    """(forward, right, up) unit vectors of the camera."""
    fwd = _unit(_sub(CAM_TARGET, CAM_POS))
    right = _unit(_cross((0.0, 1.0, 0.0), fwd))
    return fwd, right, _cross(fwd, right)


def fog_start():
    """Distance from the camera to just behind the main object, where the depth fog begins."""
    center, scale, _ = OBJECTS[0]
    return math.dist(CAM_POS, center) + scale
