"""The scene Z-Picker draws: shapes, light rig, camera and every adjustable parameter with its
default and range. Pure Python (no Qt/Krita imports); the shaders in shaders/ do the rendering.

All colours in `params` are "#rrggbb" sRGB strings; shading happens in linear light.
"""

import math

# Every shape is a triangle mesh, meshes/<name>.npz, prepared from a model by tools/prep_mesh.py.
SHAPES = ("sphere", "sphere_low", "suzanne")
SHAPE_LABELS = {"sphere_low": "Low-poly sphere"}  # others: capitalised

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
    # ---- material, after Blender's Principled BSDF (the base colour is the picked colour)
    "metallic": 0.0,  # 0 = dielectric (paint, plastic), 1 = metal: reflects in its own colour
    "roughness": 0.35,
    "diffuse_rough": 0.0,  # Blender's separate Diffuse > Roughness (Oren-Nayar) control
    "ior": 1.5,  # index of refraction: dielectric reflectance and transmission bending
    "alpha": 1.0,  # 0 = invisible: see-through without bending light
    "thin_wall": False,  # transmission through a thin shell: no bending, as a bubble or window
    "sss": 0.25,  # subsurface weight: share of diffuse light that travels under the surface
    "sss_radius": "#ff7c59",  # RGB scattering radius, like Blender's Principled radius input
    "sss_scale": 0.15,  # scale in scene units; the shapes are 2 units tall
    "sss_anisotropy": 0.0,  # Henyey-Greenstein directionality; positive = forward scattering
    "specular": 0.5,  # specular IOR level: 0.5 = the IOR's reflectance, 0 none, 1 twice it
    "env_reflections": True,  # show the world in material reflections; direct light highlights remain
    "spec_tint": "#ffffff",  # colour of the dielectric specular reflection
    "spec_distribution": "multi",  # GGX or energy-conserving Multiscatter GGX
    "spec_anisotropy": 0.0,
    "spec_rotation": 0.0,  # full turn at 1.0; uses a generated tangent because no tangent input exists
    "glass": 0.0,  # transmission weight: 1 = clear glass tinted by the base colour
    "coat": 0.0,  # clear coat weight: a glossy layer on top of everything else
    "coat_rough": 0.03,
    "coat_ior": 1.5,
    "coat_tint": "#ffffff",  # colour of the coat, which tints everything beneath it
    "sheen": 0.0,  # sheen weight: velvet / dust glow at grazing angles
    "sheen_rough": 0.5,
    "sheen_tint": "#ffffff",
    "emission": 0.0,  # emission strength (GI: the shapes light the scene)
    "emission_color": "",  # "" = the base colour
    "film": 0.0,  # thin film thickness in nanometres (0 = none): soap-bubble iridescence
    "film_ior": 1.33,
    # toon shading: the direct light split into flat bands; ambient and bounce light stay smooth
    "toon": 0.0,
    "toon_bands": 2,  # tones the direct light is split into (2 = lit / shadow)
    "toon_soft": 0.0,  # band edge softness: 0 = hard
    "toon_pos": 0.7,  # where the band edges sit: edge k of N at toon_pos * k / N of full light
    "toon_shadow": "#898989",  # colour of the deepest band, times the light (grey = darker light)
    "toon_spec_size": 0.35,  # toon highlight size (as a roughness)
    "toon_spec_hard": 1.0,  # toon highlight edge: 1 = hard
    "toon_rim": 0.45,  # toon rim band width
    # ---- render
    "exposure": 1.0,
    "tonemap": "soft",  # one of TONEMAPS
    "aa": True,  # 2x2 supersampled anti-aliasing
    "gi": False,  # global illumination: progressive path tracing when idle
    "gi_samples": 256,  # samples per pixel before refinement stops
    "gi_bounces": 4,  # light bounces per path
    "gi_clamp": 16.0,  # brightest a single path may be: removes rare bright speckles (fireflies)
    "gi_denoise": 0.5,  # edge-preserving smoothing of the noise while samples add up
    "dof_aperture": 0.0,  # lens radius: 0 = everything sharp
    "dof_focus": 5.3,  # distance from the camera that is in focus (5.3 = front of the main shape)
    "flat": False,  # albedo view: unlit flat colours
    # ---- world
    "hdri": "",  # path of a Radiance .hdr environment image; "" = the gradient sky
    "hdri_strength": 1.0,
    "hdri_rotation": 0.0,  # degrees
    "ambient": 0.40,  # sky/ground fill strength
    "ao": 1.0,  # ambient occlusion strength (0 = off)
    "fog": 0.0,
    "ground_on": True,  # the ground plane; off: the shapes float in the sky
    "ground_reflect": 0.0,  # ground plane reflectivity
    "ground_rough": 0.3,  # ground plane roughness (blur of its reflection)
    # ---- shape
    "faceted": False,  # flat faces: each triangle's own normal instead of smooth normals
    "rotation": 0.0,  # degrees the shapes are turned about the vertical axis
}
# Tone mapping: "soft" = linear with a gentle highlight roll-off, "agx" = AgX (filmic, keeps
# saturated highlights from skewing hue), "aces" = ACES fitted curve (contrasty, filmic).
TONEMAPS = ("soft", "agx", "aces")
SPEC_DISTRIBUTIONS = ("ggx", "multi")
for _n, _light in enumerate(LIGHT_DEFAULTS, 1):
    DEFAULTS.update({lkey(_n, f): _light[f] for f in LIGHT_FIELDS})

# (min, max) used by the UI and for clamping.
RANGES = {
    "metallic": (0, 1),
    "roughness": (0, 1),
    "diffuse_rough": (0, 1),
    "ior": (1.0, 3.0),
    "alpha": (0, 1),
    "sss": (0, 1),
    "sss_scale": (0.0, 1.0),
    "sss_anisotropy": (-0.9, 0.9),
    "specular": (0, 1),
    "spec_anisotropy": (0, 1),
    "spec_rotation": (0, 1),
    "glass": (0, 1),
    "coat": (0, 1),
    "coat_rough": (0, 1),
    "coat_ior": (1.0, 3.0),
    "sheen": (0, 1),
    "sheen_rough": (0, 1),
    "emission": (0, 4),
    "film": (0, 1500),
    "film_ior": (1.0, 3.0),
    "toon": (0, 1),
    "toon_bands": (2, 6),
    "toon_soft": (0, 1),
    "toon_pos": (0.2, 1.4),
    "toon_spec_size": (0.05, 1),
    "toon_spec_hard": (0, 1),
    "toon_rim": (0, 1),
    "exposure": (0.3, 2.5),
    "gi_samples": (64, 2048),
    "gi_bounces": (1, 8),
    "gi_clamp": (1, 64),
    "gi_denoise": (0, 1),
    "dof_aperture": (0, 0.3),
    "dof_focus": (2, 20),
    "hdri_strength": (0, 4),
    "hdri_rotation": (-180, 180),
    "ambient": (0, 1.5),
    "ao": (0, 2),
    "fog": (0, 1),
    "ground_reflect": (0, 1),
    "ground_rough": (0.05, 1),
    "rotation": (-180, 180),
}
for _n in range(1, LIGHT_COUNT + 1):
    RANGES.update({lkey(_n, f): r for f, r in LIGHT_RANGES.items()})


CAM_POS = (0.0, 1.5, -6.2)
CAM_TARGET = (0.0, 0.95, 0.0)
TAN_HALF_FOV = math.tan(math.radians(15.0))

# (center, scale, yaw degrees). y = scale so the shape rests on y=0.
OBJECTS = (
    ((0.0, 1.0, -1.5), 1.0, 0.0),  # main subject: centered and closer to the camera
)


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
