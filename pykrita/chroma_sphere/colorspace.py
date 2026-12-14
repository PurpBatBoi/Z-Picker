"""Colour models for the picker sliders. Each model converts sRGB floats (0..1) to/from display values."""

import colorsys


def _lin(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _gam(c):
    c = max(c, 0.0)
    return c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


_XN, _YN, _ZN = 0.95047, 1.0, 1.08883


def rgb_to_lab(r, g, b):
    r, g, b = _lin(r), _lin(g), _lin(b)
    x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / _XN
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / _ZN
    f = lambda t: t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116
    fx, fy, fz = f(x), f(y), f(z)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def lab_to_rgb(L, a, b):
    fy = (L + 16) / 116
    fx, fz = fy + a / 500, fy - b / 200
    inv = lambda t: t**3 if t**3 > 0.008856 else (t - 16 / 116) / 7.787
    x, y, z = inv(fx) * _XN, inv(fy), inv(fz) * _ZN
    r = 3.2406 * x - 1.5372 * y - 0.4986 * z
    g = -0.9689 * x + 1.8758 * y + 0.0415 * z
    bl = 0.0557 * x - 0.2040 * y + 1.0570 * z
    return _gam(r), _gam(g), _gam(bl)


def rgb_to_cmyk(r, g, b):
    k = 1 - max(r, g, b)
    if k >= 1:
        return 0.0, 0.0, 0.0, 1.0
    return (1 - r - k) / (1 - k), (1 - g - k) / (1 - k), (1 - b - k) / (1 - k), k


def cmyk_to_rgb(c, m, y, k):
    return (1 - c) * (1 - k), (1 - m) * (1 - k), (1 - y) * (1 - k)


class Model:
    """names/ranges describe the display values; to_vals/from_vals convert from/to sRGB floats."""

    def __init__(self, names, ranges, to_vals, from_vals):
        self.names, self.ranges, self.to_vals, self.from_vals = (
            names,
            ranges,
            to_vals,
            from_vals,
        )


MODELS = {
    "HSB": Model(
        "HSB",
        [(0, 360), (0, 100), (0, 100)],
        lambda r, g, b: tuple(
            x * k for x, k in zip(colorsys.rgb_to_hsv(r, g, b), (360, 100, 100))
        ),
        lambda h, s, v: colorsys.hsv_to_rgb(
            (h % 360) / 360, min(max(s, 0), 100) / 100, min(max(v, 0), 100) / 100
        ),
    ),
    "RGB": Model(
        "RGB",
        [(0, 255)] * 3,
        lambda r, g, b: (r * 255, g * 255, b * 255),
        lambda r, g, b: (r / 255, g / 255, b / 255),
    ),
    "LAB": Model("LAB", [(0, 100), (-128, 127), (-128, 127)], rgb_to_lab, lab_to_rgb),
    "CMYK": Model(
        "CMYK",
        [(0, 100)] * 4,
        lambda r, g, b: tuple(x * 100 for x in rgb_to_cmyk(r, g, b)),
        lambda c, m, y, k: cmyk_to_rgb(c / 100, m / 100, y / 100, k / 100),
    ),
}
