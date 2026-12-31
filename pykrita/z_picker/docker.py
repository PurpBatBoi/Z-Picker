import json
import math
import os

from krita import DockWidget, Krita

try:
    from PyQt5.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
    from PyQt5.QtGui import (
        QColor,
        QIcon,
        QLinearGradient,
        QPainter,
        QPen,
        QPixmap,
        QTextOption,
    )
    from PyQt5.QtWidgets import QOpenGLWidget
    from PyQt5.QtWidgets import (
        QCheckBox,
        QBoxLayout,
        QColorDialog,
        QFileDialog,
        QComboBox,
        QDoubleSpinBox,
        QFrame,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QPushButton,
        QScrollArea,
        QSizePolicy,
        QSlider,
        QStackedWidget,
        QTabWidget,
        QVBoxLayout,
        QWidget,
    )
except ImportError:  # Krita 6
    from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
    from PyQt6.QtGui import (
        QColor,
        QIcon,
        QLinearGradient,
        QPainter,
        QPen,
        QPixmap,
        QTextOption,
    )
    from PyQt6.QtOpenGLWidgets import QOpenGLWidget
    from PyQt6.QtWidgets import (
        QCheckBox,
        QBoxLayout,
        QColorDialog,
        QFileDialog,
        QComboBox,
        QDoubleSpinBox,
        QFrame,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QPushButton,
        QScrollArea,
        QSizePolicy,
        QSlider,
        QStackedWidget,
        QTabWidget,
        QVBoxLayout,
        QWidget,
    )

from . import scene
from .colorspace import MODELS

PRESETS_PATH = os.path.join(os.path.dirname(__file__), "presets.json")
SETTINGS_GROUP, SETTINGS_KEY = "z_picker", "state"
# Where versions named "Chroma Sphere" kept their state: read once if there is no state yet.
LEGACY_SETTINGS = ("chroma_sphere", "state2")
GI_SPP, GI_SETTLE_MS = 2, 200  # global illumination: samples per frame, idle delay (ms)
ACCENT = "#35a7ff"
BASE_DEFAULT = "#8b6fd0"
MATERIAL_PRESETS = {
    "Matte paint": {
        "metallic": 0.0,
        "roughness": 0.72,
        "specular": 0.5,
        "coat": 0.0,
        "sheen": 0.0,
    },
    "Glossy plastic": {
        "metallic": 0.0,
        "roughness": 0.16,
        "specular": 0.5,
        "coat": 0.18,
        "coat_rough": 0.08,
        "sheen": 0.0,
    },
    "Skin": {
        "metallic": 0.0,
        "roughness": 0.48,
        "specular": 0.42,
        "coat": 0.0,
        "sheen": 0.08,
        "sss": 0.32,
    },
    "Metal": {
        "metallic": 1.0,
        "roughness": 0.28,
        "specular": 0.5,
        "coat": 0.0,
        "sheen": 0.0,
    },
    "Glass": {
        "metallic": 0.0,
        "roughness": 0.04,
        "specular": 0.5,
        "glass": 1.0,
        "alpha": 1.0,
        "thin_wall": False,
        "coat": 0.0,
    },
    "Velvet": {
        "metallic": 0.0,
        "roughness": 0.82,
        "specular": 0.35,
        "glass": 0.0,
        "coat": 0.0,
        "sheen": 0.65,
        "sheen_rough": 0.72,
    },
}
MATERIAL_KEYS = (
    "metallic",
    "roughness",
    "diffuse_rough",
    "ior",
    "alpha",
    "thin_wall",
    "sss",
    "sss_radius",
    "sss_scale",
    "sss_anisotropy",
    "specular",
    "env_reflections",
    "spec_tint",
    "spec_distribution",
    "spec_anisotropy",
    "spec_rotation",
    "glass",
    "coat",
    "coat_rough",
    "coat_ior",
    "coat_tint",
    "sheen",
    "sheen_rough",
    "sheen_tint",
    "emission",
    "emission_color",
    "film",
    "film_ior",
)

# (key in params or "base", header label, footer mode label)
SLOTS = (
    ("base", "SPHERE COLOR", "BASE MODE"),
    ("sky_top", "SKY TOP COLOR", "SKY MODE"),
    ("sky_horizon", "SKY HORIZON COLOR", "HORIZON MODE"),
    ("ground", "GROUND PLANE COLOR", "GROUND MODE"),
)
# Panel rows: (key, label, readout format) is a slider; ("switch", key, label) an on/off switch;
# ("color", key, label) a colour swatch; ("tonemap",) and ("hdri",) the tone mapping and HDRI rows.
# Sections: (name, title, rows), shown collapsible.
# The material panel, after Blender's Principled BSDF. The base colour is the picked colour.
MATERIAL_TOP = (
    ("metallic", "METALLIC", "pct"),
    ("roughness", "ROUGHNESS", "pct"),
    ("ior", "IOR", "num2"),
    ("alpha", "ALPHA", "pct"),
)
MATERIAL_SECTIONS = (
    ("diffuse", "DIFFUSE", (("diffuse_rough", "ROUGHNESS", "pct"),)),
    (
        "subsurface",
        "SUBSURFACE",
        (
            ("sss", "WEIGHT", "pct"),
            ("color", "sss_radius", "RADIUS"),
            ("sss_scale", "SCALE", "num2"),
            ("sss_anisotropy", "ANISOTROPY", "num2"),
        ),
    ),
    (
        "specular",
        "SPECULAR",
        (
            ("distribution",),
            ("specular", "IOR LEVEL", "pct"),
            ("switch", "env_reflections", "WORLD REFLECTIONS"),
            ("color", "spec_tint", "TINT"),
            ("spec_anisotropy", "ANISOTROPY", "pct"),
            ("spec_rotation", "ANISO ROTATION", "pct"),
        ),
    ),
    (
        "transmission",
        "TRANSMISSION",
        (
            ("glass", "WEIGHT", "pct"),
            ("switch", "thin_wall", "THIN WALL"),
        ),
    ),
    (
        "coat",
        "COAT",
        (
            ("coat", "WEIGHT", "pct"),
            ("coat_rough", "ROUGHNESS", "pct"),
            ("coat_ior", "IOR", "num2"),
            ("color", "coat_tint", "TINT"),
        ),
    ),
    (
        "sheen",
        "SHEEN",
        (
            ("sheen", "WEIGHT", "pct"),
            ("sheen_rough", "ROUGHNESS", "pct"),
            ("color", "sheen_tint", "TINT"),
        ),
    ),
    (
        "emission",
        "EMISSION",
        (("color", "emission_color", "COLOR"), ("emission", "STRENGTH", "num")),
    ),
    ("film", "THIN FILM", (("film", "THICKNESS", "nm"), ("film_ior", "IOR", "num2"))),
    (
        "toon",
        "TOON SHADING",
        (
            ("toon", "AMOUNT", "pct"),
            ("toon_bands", "BANDS", "int"),
            ("toon_soft", "BAND SOFTNESS", "pct"),
            ("toon_pos", "BAND POSITION", "num2"),
            ("color", "toon_shadow", "SHADOW COLOR"),
            ("toon_spec_size", "HIGHLIGHT SIZE", "pct"),
            ("toon_spec_hard", "HIGHLIGHT HARDNESS", "pct"),
            ("toon_rim", "RIM WIDTH", "pct"),
        ),
    ),
)
# The render & world panel.
RENDER_SECTIONS = (
    (
        "render",
        "RENDER",
        (
            ("exposure", "EXPOSURE", "num"),
            ("tonemap",),
            ("switch", "aa", "ANTI-ALIASING"),
        ),
    ),
    (
        "gi",
        "GLOBAL ILLUMINATION",
        (
            ("switch", "gi", "PATH TRACING"),
            ("gi_samples", "SAMPLES", "int"),
            ("gi_bounces", "BOUNCES", "int"),
            ("gi_clamp", "FIREFLY CLAMP", "num"),
            ("gi_denoise", "DENOISE", "pct"),
            ("dof_aperture", "DEPTH OF FIELD", "pct"),
            ("dof_focus", "FOCUS DISTANCE", "num"),
        ),
    ),
    (
        "world",
        "WORLD",
        (
            ("hdri",),
            ("hdri_strength", "HDRI STRENGTH", "num"),
            ("hdri_rotation", "HDRI ROTATION", "deg"),
            ("ambient", "AMBIENT LIGHT", "pct"),
            ("ao", "AMBIENT OCCLUSION", "num"),
        ),
    ),
    (
        "ground",
        "GROUND",
        (
            ("switch", "ground_on", "SHOW GROUND"),
            ("ground_reflect", "REFLECTIVITY", "pct"),
            ("ground_rough", "ROUGHNESS", "pct"),
        ),
    ),
)
SECTIONS_OPEN = ("render",)  # sections shown expanded until the user collapses them
TIPS = {
    "metallic": "0 = paint, plastic, stone; 1 = metal: no diffuse light, reflects in the base colour",
    "roughness": "Blur of reflections and size of highlights. Below 30% the shapes' reflections are\n"
    "ray-traced (slower)",
    "diffuse_rough": "Oren-Nayar rough diffuse response. Zero is Lambert; higher values flatten diffuse shading",
    "ior": "Index of refraction: how much the surface reflects head-on, and how glass bends light",
    "alpha": "Transparency: lower lets the background show through, unbent",
    "sss": "Share of the diffuse light that travels under the surface (skin, wax, jade)",
    "sss_radius": "Scattering distance per RGB channel, like Blender's Subsurface Radius",
    "sss_scale": "Scale applied to the RGB subsurface radius",
    "sss_anisotropy": "Direction of subsurface scattering: negative is backward, positive is forward",
    "specular": "Reflection strength: 50% = what the IOR gives, 0 = none, 100% = twice that",
    "env_reflections": "Show the sky and scene in material reflections. Direct light highlights stay on when off.",
    "spec_tint": "Colour of the reflections of non-metals; edge colour of metals",
    "spec_distribution": "GGX is faster; Multiscatter GGX conserves energy on rough surfaces",
    "spec_anisotropy": "Elongates specular highlights along a generated tangent direction",
    "spec_rotation": "Rotate the generated anisotropy direction through one full turn",
    "glass": "Transmission: 100% = clear glass coloured by the base colour",
    "thin_wall": "A thin shell (bubble, window): light goes through unbent",
    "coat": "A clear glossy layer on top of everything (car paint, lacquer)",
    "coat_tint": "Colour of the coat: tints everything beneath it",
    "sheen": "Soft glow at grazing angles (velvet, cloth, dust)",
    "emission_color": "Colour the shapes glow in. Default: the base colour",
    "emission": "Glow strength. With global illumination the shapes light the scene",
    "film": "Thin film (soap bubble, oil slick): rainbow-coloured reflections. 0 = none",
    "film_ior": "Index of refraction of the film",
    "toon": "Cel shading: the lights' direct light in flat bands. Ambient light and global\n"
    "illumination's bounce light stay smooth",
    "toon_bands": "Tones the direct light is split into (2 = lit / shadow)",
    "toon_soft": "Softness of the band edges",
    "toon_pos": "Where the band edges sit: higher = more of the shape in shadow",
    "toon_shadow": "Colour of the deepest band, as a share of full light (darker = darker shadows)",
    "toon_spec_size": "Size of the flat highlight",
    "toon_spec_hard": "Edge of the highlight and rim: 100% = hard",
    "toon_rim": "Width of the rim light band",
    "aa": "Smooth edges by rendering 4 samples per pixel (slower)",
    "gi": "Path-traced bounce light and colour bleeding. Refines for ~1-2 s after each change;\n"
    "the albedo view uses the fast renderer instead. With toon shading the bands stay.",
    "ground_on": "Show the ground. Off: the shapes float in the sky, lit by it from below too.",
}
TONEMAP_LABELS = {"soft": "Soft roll-off", "agx": "AgX", "aces": "ACES"}
LIGHT_SLIDERS = (  # (field, label, readout format)
    ("power", "POWER", "num"),
    ("az", "AROUND", "deg"),
    ("el", "HEIGHT", "deg"),
    ("shadow", "SHADOW SHARPNESS", "shadow"),
    ("size", "LIGHT SIZE (GI)", "angle"),
    ("spec", "SPECULAR", "pct"),
    ("rim", "RIM / EDGE", "pct"),
)

STYLE = """
QWidget#root { background:#262626; }
QWidget { color:#cfcfcf; }
QLabel#caption { color:#8a8a8a; font-size:10px; letter-spacing:1px; }
QLabel#mode { color:#6e6e6e; font-size:10px; letter-spacing:1px; }
QFrame#bar { background:#1d1d1f; border-bottom:1px solid #111; }
QFrame#controlpanel { background:#202226; border-left:1px solid #111; }
QFrame#popup { background:rgba(34,36,40,238); border:1px solid #4a4a4a; border-radius:6px; }
QScrollArea#popupScroll, QScrollArea#popupScroll > QWidget, QWidget#popupBody { background:transparent; }
QScrollBar:vertical { background:transparent; width:8px; }
QScrollBar::handle:vertical { background:#555; border-radius:4px; min-height:20px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height:0; }
QFrame#popup QLabel#head { color:#8a8a8a; font-size:10px; letter-spacing:1px; }
QPushButton#section { background:transparent; border:none; border-bottom:1px solid #3c3c3e; border-radius:0;
    color:#b8b8b8; font-size:10px; letter-spacing:1px; text-align:left; padding:5px 0 3px 0; }
QPushButton#section:hover { color:#ffffff; }
QPushButton#chip { background:transparent; border:1px solid #3c3c3e; border-radius:3px; font-size:10px;
    padding:1px 6px; color:#8a8a8a; }
QPushButton#chip:checked { background:#2a3a4c; color:%(accent)s; }
QFrame#timebar { background:rgba(20,28,20,170); border-radius:8px; }
QToolButton, QPushButton { background:#2f2f31; border:1px solid #3c3c3e; border-radius:4px; padding:3px 8px; }
QPushButton:hover, QToolButton:hover { background:#3a3a3d; }
QPushButton#flat, QToolButton#flat { background:transparent; border:none; }
QPushButton#flat:checked, QToolButton#flat:checked { background:#2a3a4c; border-radius:4px; }
QLineEdit, QComboBox, QDoubleSpinBox { background:#1d1d1f; border:1px solid #3c3c3e; border-radius:3px; padding:2px 4px; }
QCheckBox::indicator { width:30px; height:16px; border-radius:8px; background:#555; }
QCheckBox::indicator:checked { background:%(accent)s; }
QSlider::groove:horizontal { height:4px; background:#444; border-radius:2px; }
QSlider::sub-page:horizontal { background:%(accent)s; border-radius:2px; }
QSlider::handle:horizontal { width:12px; height:12px; margin:-5px 0; border-radius:6px; background:#eee; }
""" % {"accent": ACCENT}


# ---------------------------------------------------------------- helpers
def hex_lerp(a, b, f):
    ca = [int(a[i : i + 2], 16) for i in (1, 3, 5)]
    cb = [int(b[i : i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(round(x + (y - x) * f) for x, y in zip(ca, cb))


def load_times():
    with open(PRESETS_PATH) as fh:
        return json.load(fh)["times"]


def time_params(times, t):
    """Interpolate the keyframes at t in 0..1 -> scene params (only keys the scene knows)."""
    pos = min(max(t, 0.0), 1.0) * (len(times) - 1)
    i = min(int(pos), len(times) - 2)
    f = pos - i
    a, b = times[i], times[i + 1]
    out = {}
    for key, va in a.items():
        if key not in scene.DEFAULTS:
            continue
        vb = b.get(key, va)
        if isinstance(va, bool):
            out[key] = va if f < 0.5 else vb
        else:
            out[key] = hex_lerp(va, vb, f) if isinstance(va, str) else va + (vb - va) * f
    return out


def shape_label(shape):
    return scene.SHAPE_LABELS.get(shape, shape.capitalize())


MARKER_X = 0.88


def light_marker(az, el):
    """Light direction -> (x, y, behind) for its on-preview marker. x follows the light's left/right
    component, y its height; `behind` marks lights from behind the subject (drawn hollow).
    """
    return (
        math.sin(math.radians(az)) * MARKER_X,
        el_to_y(el),
        math.cos(math.radians(az)) > 1e-6,
    )


def marker_to_az(x, behind):
    """Inverse of light_marker's x, keeping the light in the same (front/behind) hemisphere."""
    a = math.degrees(math.asin(min(max(x / MARKER_X, -1.0), 1.0)))
    az = a if behind else 180 - a
    return (az + 180) % 360 - 180


def make_icon(kind):
    icon = QIcon()
    for color, state in (("#a8a8a8", QIcon.State.Off), (ACCENT, QIcon.State.On)):
        pm = QPixmap(22, 22)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor(color), 1.6)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        if kind == "material":  # vertical sliders
            for x, y in ((5, 8), (11, 14), (17, 6)):
                p.drawLine(x, 3, x, 19)
                p.setBrush(QColor(color))
                p.drawEllipse(QPointF(x, y), 2.3, 2.3)
        elif kind == "time":  # horizontal sliders
            for y, x in ((6, 14), (11, 7), (16, 12)):
                p.drawLine(3, y, 19, y)
                p.setBrush(QColor(color))
                p.drawEllipse(QPointF(x, y), 2.3, 2.3)
        elif kind == "albedo":  # half-filled disc
            p.drawEllipse(QPointF(11, 11), 7.5, 7.5)
            p.setBrush(QColor(color))
            p.drawChord(QRectF(3.5, 3.5, 15, 15), 90 * 16, 180 * 16)
        elif kind == "bulb":
            p.drawEllipse(QPointF(11, 9), 5.5, 5.5)
            p.drawLine(8, 16, 14, 16)
            p.drawLine(9, 19, 13, 19)
        elif kind == "channels":  # colour channel rows: swatch + slider
            for y in (6, 11, 16):
                p.drawLine(9, y, 19, y)
                p.fillRect(QRectF(2.5, y - 2, 4, 4), QColor(color))
        elif kind == "world":  # sun over the horizon
            p.drawLine(3, 17, 19, 17)
            p.drawArc(QRectF(6.5, 8.5, 9, 9), 0, 180 * 16)
            for dx, dy in ((-7, -1), (-5, -6), (0, -8), (5, -6), (7, -1)):
                p.drawLine(
                    QPointF(11 + dx * 0.8, 13 + dy * 0.8), QPointF(11 + dx, 13 + dy)
                )
        elif kind == "globe":
            p.drawEllipse(QPointF(11, 11), 7.5, 7.5)
            p.drawEllipse(QPointF(11, 11), 3.2, 7.5)
            p.drawLine(3, 11, 19, 11)
        p.end()
        icon.addPixmap(pm, QIcon.Mode.Normal, state)
    return icon


def tool_button(kind, tip):
    b = QPushButton()
    b.setObjectName("flat")
    b.setIcon(make_icon(kind))
    b.setCheckable(True)
    b.setToolTip(tip)
    b.setFixedSize(30, 28)
    return b


# ---------------------------------------------------------------- widgets
class GradientSlider(QWidget):
    """Horizontal 0..1 slider whose groove shows a gradient supplied by `stops()`."""

    valueChanged = pyqtSignal(float)

    def __init__(self, stops, parent=None):
        super().__init__(parent)
        self._stops, self.value = stops, 0.0
        self.setFixedHeight(18)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def setValue(self, v):
        self.value = min(max(v, 0.0), 1.0)
        self.update()

    def _from_x(self, x):
        self.setValue((x - 8) / max(self.width() - 16, 1))
        self.valueChanged.emit(self.value)

    def mousePressEvent(self, e):
        self._from_x(e.pos().x())

    def mouseMoveEvent(self, e):
        self._from_x(e.pos().x())

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        groove = QRectF(8, 5, self.width() - 16, 8)
        grad = QLinearGradient(groove.left(), 0, groove.right(), 0)
        stops = self._stops()
        for i, c in enumerate(stops):
            grad.setColorAt(i / max(len(stops) - 1, 1), c)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(grad)
        p.drawRoundedRect(groove, 4, 4)
        x = groove.left() + self.value * groove.width()
        p.setPen(QPen(QColor(60, 60, 60), 1.5))
        p.setBrush(QColor(240, 240, 240))
        p.drawEllipse(QPointF(x, 9), 7, 7)


class HueCube(QWidget):
    """Saturation/brightness square + vertical hue strip."""

    changed = pyqtSignal(float, float, float)  # h, s, v in 0..1

    STRIP = 22

    def __init__(self, parent=None):
        super().__init__(parent)
        self.h = self.s = self.v = 0.0
        self.setMinimumHeight(130)
        self._drag = None

    def set_hsv(self, h, s, v):
        self.h, self.s, self.v = h, s, v
        self.update()

    def _square(self):
        return QRectF(0, 0, self.width() - self.STRIP - 8, self.height())

    def _strip(self):
        return QRectF(self.width() - self.STRIP, 0, self.STRIP, self.height())

    def _apply(self, pt):
        if self._drag == "sv":
            r = self._square()
            self.s = min(max((pt.x() - r.left()) / r.width(), 0), 1)
            self.v = 1 - min(max((pt.y() - r.top()) / r.height(), 0), 1)
        else:
            r = self._strip()
            self.h = min(max((pt.y() - r.top()) / r.height(), 0), 0.9999)
        self.changed.emit(self.h, self.s, self.v)
        self.update()

    def mousePressEvent(self, e):
        pt = QPointF(e.pos())
        self._drag = (
            "sv"
            if self._square().contains(pt)
            else "h" if self._strip().contains(pt) else None
        )
        if self._drag:
            self._apply(pt)

    def mouseMoveEvent(self, e):
        if self._drag:
            self._apply(QPointF(e.pos()))

    def mouseReleaseEvent(self, _):
        self._drag = None

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        sq, st = self._square(), self._strip()
        g = QLinearGradient(sq.left(), 0, sq.right(), 0)
        g.setColorAt(0, QColor(255, 255, 255))
        g.setColorAt(1, QColor.fromHsvF(self.h, 1, 1))
        p.fillRect(sq, g)
        g = QLinearGradient(0, sq.top(), 0, sq.bottom())
        g.setColorAt(0, QColor(0, 0, 0, 0))
        g.setColorAt(1, QColor(0, 0, 0, 255))
        p.fillRect(sq, g)
        g = QLinearGradient(0, st.top(), 0, st.bottom())
        for i in range(7):
            g.setColorAt(i / 6, QColor.fromHsvF(min(i / 6, 0.9999), 1, 1))
        p.fillRect(st, g)
        p.setPen(QPen(QColor(255, 255, 255), 2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(
            QPointF(
                sq.left() + self.s * sq.width(), sq.top() + (1 - self.v) * sq.height()
            ),
            5,
            5,
        )
        y = st.top() + self.h * st.height()
        p.drawRect(QRectF(st.left() - 1, y - 2, st.width() + 2, 4))


class TimeLabels(QWidget):
    """Keyframe names aligned with the time slider; click one to jump there."""

    picked = pyqtSignal(float)

    def __init__(self, times, parent=None):
        super().__init__(parent)
        self.times = times
        self.setFixedHeight(16)

    def _x(self, i):
        return 8 + i / max(len(self.times) - 1, 1) * (self.width() - 16)

    def mousePressEvent(self, e):
        i = min(range(len(self.times)), key=lambda k: abs(self._x(k) - e.pos().x()))
        self.picked.emit(i / max(len(self.times) - 1, 1))

    def paintEvent(self, _):
        p = QPainter(self)
        f = p.font()
        f.setPointSizeF(max(f.pointSizeF() - 1.5, 6))
        p.setFont(f)
        fm = p.fontMetrics()
        for i, k in enumerate(self.times):
            name = k["name"]
            x = min(
                max(self._x(i) - fm.horizontalAdvance(name) / 2, 0),
                self.width() - fm.horizontalAdvance(name),
            )
            p.setPen(QColor(k.get("tint", "#cccccc")))
            p.drawText(QPointF(x, 12), name)


TRACK_TOP, TRACK_BOTTOM = 0.85, -0.85


def el_to_y(el):
    """Light height (-90..90 deg) -> marker y in view NDC."""
    return TRACK_BOTTOM + (min(max(el, -90), 90) + 90) / 180 * (
        TRACK_TOP - TRACK_BOTTOM
    )


def y_to_el(y):
    return min(
        max(-90 + (y - TRACK_BOTTOM) / (TRACK_TOP - TRACK_BOTTOM) * 180, -90), 90
    )


class RenderView(QOpenGLWidget):
    """The preview: the GPU scene (drawn in this widget's own GL context, so Qt handles all context
    switching alongside Krita's canvas), light markers and overlay panels. If the GPU path can't start,
    it shows the error instead.

    Markers are (id, x, y, colour, enabled, behind) in NDC, one per light. Drag a marker up/down for the
    light's height and sideways to swing it around the subject. Clicking elsewhere picks the lit colour.
    """

    markerPressed = pyqtSignal(int)
    markerDragged = pyqtSignal(int, float, float)  # light id, new NDC x, y
    released = pyqtSignal()
    picked = pyqtSignal(QColor)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.markers, self.selected = [], None
        self.scene = None  # (params, albedo hex) for the GPU path
        self._settled = (
            False  # True once nothing has changed for GI_SETTLE_MS: start/continue GI
        )
        self._settle = QTimer(self)
        self._settle.setSingleShot(True)
        self._settle.timeout.connect(self._on_settled)
        self.gpu, self.gpu_error = None, None
        self._grabbing = (
            False  # True while grabbing pixels for the colour picker (no markers)
        )
        self._drag = self._hover = None
        self.overlays = []  # (widget, anchor)
        self.setMouseTracking(True)
        self.setMinimumHeight(180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def _rect(self):
        # Render into the whole preview. cameraRay() adjusts the horizontal field of view to this
        # aspect ratio, so the sphere stays round without letterboxing or cropping.
        return QRectF(0, 0, self.width(), self.height())

    def _pt(self, x, y):
        r = self._rect()
        return QPointF(
            r.center().x() + x * r.width() / 2, r.center().y() - y * r.height() / 2
        )

    def _ndc_y(self, py):
        r = self._rect()
        return (r.center().y() - py) / (r.height() / 2)

    def layout_overlays(self):
        r = self._rect()
        # popups stop above the bottom bar (time of day), which would hide their last rows
        bottom = r.bottom()
        for w, anchor in self.overlays:
            if anchor == "bottom" and w.isVisible():
                bottom = min(bottom, r.bottom() - 10 - w.sizeHint().height())
        for w, anchor in self.overlays:
            if not w.isVisible():
                continue
            if isinstance(w, Popup):
                w.fit(int(r.width() - 16), int(bottom - r.top() - 16))
            else:
                w.adjustSize()
            if anchor == "left":
                w.move(int(r.left() + 8), int(r.top() + 8))
            elif anchor == "right":
                w.move(int(r.right() - 8 - w.width()), int(r.top() + 8))
            else:  # bottom, full width
                w.setFixedWidth(int(r.width() - 20))
                w.move(int(r.left() + 10), int(r.bottom() - 10 - w.sizeHint().height()))
            w.raise_()

    def resizeEvent(self, e):
        super().resizeEvent(e)  # QOpenGLWidget resizes its framebuffer here
        self.layout_overlays()

    def set_scene(self, params, albedo):
        """New scene to show. Global illumination restarts once the scene stops changing."""
        self.scene = (params, albedo)
        self._settled = False
        self._settle.start(GI_SETTLE_MS)
        if self.gpu is not None:
            self.gpu.gi_reset()
        self.update()

    def _on_settled(self):
        self._settled = True
        self.update()

    def _gi_active(self):
        """Path trace now? Not in the albedo view, which keeps the fast renderer."""
        if (
            self.gpu is None
            or self.gpu.pt_prog is None
            or self.scene is None
            or self._drag
        ):
            return False
        p = self.scene[0]
        return bool(p.get("gi")) and not p.get("flat") and self._settled

    def _gi_target(self):
        return int(round(self.scene[0]["gi_samples"]))

    # ---- OpenGL lifecycle (Qt makes our context current around these calls)
    def initializeGL(self):
        ctx = self.context()
        # e.g. when the docker is floated/re-docked
        ctx.aboutToBeDestroyed.connect(self._release_gl)
        try:
            from .gpu import GpuScene

            self.gpu = GpuScene(ctx)
            self.gpu_error = None
        except Exception as exc:  # no usable GL (or a PyQt6 build): show why
            self._gpu_error(exc)

    def _release_gl(self):
        if self.gpu is not None:
            self.makeCurrent()
            self.gpu.destroy()
            self.gpu = None
            self.doneCurrent()

    def _gpu_error(self, exc):
        """The preview can't be drawn: free what the GPU path holds and show `exc` instead."""
        print("Z-Picker: preview unavailable (%s)" % exc)
        if self.gpu is not None:
            self.gpu.destroy()  # called with our context current (initializeGL / paintGL)
        self.gpu, self.gpu_error = None, str(exc)

    def paintGL(self):
        r = self._rect()
        if self.gpu is not None:
            self.gpu.clear(0.149, 0.149, 0.149)
            if self.scene is not None:
                dpr = self.devicePixelRatioF()
                x, w, h = (
                    round(r.left() * dpr),
                    round(r.width() * dpr),
                    round(r.height() * dpr),
                )
                # GL counts from the bottom
                y = round(self.height() * dpr) - round(r.bottom() * dpr)
                shown = False
                if self._gi_active():
                    try:
                        target = self._gi_target()
                        self.gpu.gi_fit(w, h)
                        if self.gpu.samples < target and not self._grabbing:
                            self.gpu.gi_step(self.scene[0], self.scene[1], w, h, GI_SPP)
                            if self.gpu.samples < target:
                                QTimer.singleShot(0, self.update)  # keep refining
                        if self.gpu.samples > 0:
                            self.gpu.gi_show(self.scene[0], x, y, w, h)
                            shown = True
                    except Exception as exc:  # GI only: keep the fast renderer working
                        print(
                            "Z-Picker: global illumination failed (%s), turned off"
                            % exc
                        )
                        self.gpu.pt_prog = None
                if not shown:
                    try:
                        self.gpu.draw(self.scene[0], self.scene[1], x, y, w, h)
                        if self.gpu.rays_pending() and not self._grabbing:
                            QTimer.singleShot(
                                0, self.update
                            )  # smoother shadows next frame
                    except Exception as exc:
                        self._gpu_error(exc)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.gpu is None:
            p.fillRect(self.rect(), QColor(38, 38, 38))
            p.setPen(QColor(220, 220, 220))
            option = QTextOption(Qt.AlignmentFlag.AlignCenter)
            option.setWrapMode(QTextOption.WrapMode.WordWrap)
            p.drawText(
                r.adjusted(12, 12, -12, -12),
                "The preview needs OpenGL 3.3.\n\n%s" % (self.gpu_error or ""),
                option,
            )
        if not self._grabbing and self.gpu is not None:  # no markers over an error
            self._paint_markers(p)
            # refinement progress
            if self._gi_active() and self.gpu.samples < self._gi_target():
                p.setPen(QColor(255, 255, 255, 150))
                p.drawText(
                    QPointF(r.right() - 120, r.bottom() - 8),
                    "GI %d / %d" % (self.gpu.samples, self._gi_target()),
                )
        p.end()

    def _paint_markers(self, p):
        active = self._drag or self._hover
        for lid, x, y, color, on, behind in self.markers:
            if lid == active:  # faint vertical track for the light being handled
                p.setPen(QPen(QColor(255, 255, 255, 70), 1))
                p.drawLine(self._pt(x, TRACK_BOTTOM), self._pt(x, TRACK_TOP))
        for lid, x, y, color, on, behind in self.markers:
            c = self._pt(x, y)
            col = QColor(color)
            col.setAlpha(235 if on else 70)
            if lid == active or lid == self.selected:
                p.setPen(QPen(QColor(255, 255, 255, 230 if lid == active else 110), 2))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(c, 18, 18)
            p.setPen(QPen(col, 2))
            # hollow = light from behind
            p.setBrush(Qt.BrushStyle.NoBrush if behind else col)
            p.drawEllipse(c, 5, 5)
            for k in range(8):
                a = k * math.pi / 4
                p.drawLine(
                    QPointF(c.x() + math.cos(a) * 8, c.y() + math.sin(a) * 8),
                    QPointF(c.x() + math.cos(a) * 12, c.y() + math.sin(a) * 12),
                )
            p.setPen(QColor(255, 255, 255, 220 if on else 90))
            p.drawText(QPointF(c.x() + 11, c.y() + 15), str(lid))

    def _marker_at(self, pt):
        for lid, x, y, _c, _on, _b in reversed(self.markers):
            c = self._pt(x, y)
            if math.hypot(pt.x() - c.x(), pt.y() - c.y()) < 20:
                return lid
        return None

    def mousePressEvent(self, e):
        pt = QPointF(e.pos())
        self._drag = self._marker_at(pt)
        if self._drag:
            self.markerPressed.emit(self._drag)
            self.update()
            return
        r = self._rect()
        if not r.contains(pt):
            return
        if self.gpu is not None:
            self._grabbing = True
            try:
                # re-renders without markers, in device pixels
                img = self.grabFramebuffer()
            finally:
                self._grabbing = False
            k = img.width() / max(self.width(), 1)
            self.picked.emit(
                img.pixelColor(
                    min(int(pt.x() * k), img.width() - 1),
                    min(int(pt.y() * k), img.height() - 1),
                )
            )

    def mouseMoveEvent(self, e):
        pt = QPointF(e.pos())
        if self._drag:
            r = self._rect()
            self.markerDragged.emit(
                self._drag,
                (pt.x() - r.center().x()) / (r.width() / 2),
                self._ndc_y(pt.y()),
            )
            return
        hover = self._marker_at(pt)
        if hover != self._hover:
            self._hover = hover
            self.setCursor(
                Qt.CursorShape.SizeAllCursor if hover else Qt.CursorShape.ArrowCursor
            )
            self.update()

    def mouseReleaseEvent(self, _):
        if self._drag:
            self._drag = None
            self.update()
            self.released.emit()

    def leaveEvent(self, _):
        if self._hover:
            self._hover = None
            self.update()


class LightCompass(QWidget):
    """Top-down direction picker. Centre = straight overhead, inner ring = horizon, outer edge = straight
    below; up = behind the subject, down = towards the camera. Shows every light; drags the selected one.
    """

    changed = pyqtSignal(float, float)  # azimuth, elevation in degrees

    def __init__(self, parent=None):
        super().__init__(parent)
        self.lights, self.selected = [], 1  # lights: [(id, az, el, colour, on)]
        self.setFixedHeight(150)

    def _geom(self):
        rad = min(self.width(), self.height()) / 2 - 12
        return QPointF(self.width() / 2, self.height() / 2), rad

    def _pos(self, az, el):
        c, rad = self._geom()
        r = (90 - el) / 180 * rad
        a = math.radians(az)
        return QPointF(c.x() + math.sin(a) * r, c.y() - math.cos(a) * r)

    def _set_from(self, pt):
        c, rad = self._geom()
        dx, dy = pt.x() - c.x(), pt.y() - c.y()
        r = min(math.hypot(dx, dy) / rad, 1.0)
        self.changed.emit(math.degrees(math.atan2(dx, -dy)), 90 - r * 180)

    def mousePressEvent(self, e):
        self._set_from(QPointF(e.pos()))

    def mouseMoveEvent(self, e):
        self._set_from(QPointF(e.pos()))

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        c, rad = self._geom()
        p.setPen(QPen(QColor(90, 90, 96), 1))
        p.setBrush(QColor(28, 30, 34))
        p.drawEllipse(c, rad, rad)
        p.setBrush(QColor(40, 44, 50))
        p.drawEllipse(c, rad / 2, rad / 2)  # horizon: inside = above, outside = below
        p.drawLine(QPointF(c.x() - rad, c.y()), QPointF(c.x() + rad, c.y()))
        p.drawLine(QPointF(c.x(), c.y() - rad), QPointF(c.x(), c.y() + rad))
        p.setBrush(QColor(150, 150, 160))
        p.drawEllipse(c, 4, 4)  # the subject
        f = p.font()
        f.setPointSizeF(max(f.pointSizeF() - 2, 6))
        p.setFont(f)
        p.setPen(QColor(130, 130, 136))
        for text, x, y in (
            ("BEHIND", 0, -rad - 2),
            ("CAMERA", 0, rad + 10),
            ("L", -rad - 8, 4),
            ("R", rad + 8, 4),
        ):
            w = p.fontMetrics().horizontalAdvance(text)
            p.drawText(QPointF(c.x() + x - w / 2, c.y() + y), text)
        for lid, az, el, color, on in self.lights:
            pt = self._pos(az, el)
            col = QColor(color)
            col.setAlpha(255 if on else 80)
            p.setPen(
                QPen(
                    (
                        QColor(255, 255, 255)
                        if lid == self.selected
                        else QColor(0, 0, 0, 160)
                    ),
                    2 if lid == self.selected else 1,
                )
            )
            p.setBrush(col)
            p.drawEllipse(
                pt, 7 if lid == self.selected else 5, 7 if lid == self.selected else 5
            )


class ParamSlider(QWidget):
    """Title + value readout above a plain slider, bound to a scene param."""

    changed = pyqtSignal(str, float)

    def __init__(self, key, title, fmt):
        super().__init__()
        # fmt: "pct", "num", "num2", "int", "deg", "angle" or "shadow"
        self.key, self.fmt = (
            key,
            fmt,
        )
        self.lo, self.hi = scene.RANGES[key]
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 2)
        lay.setSpacing(2)
        head = QHBoxLayout()
        self.title, self.readout = QLabel(title), QLabel()
        self.title.setObjectName("head")
        head.addWidget(self.title, 1)
        head.addWidget(self.readout)
        self.title.setVisible(bool(title))  # compact mode: slider only
        self.readout.setVisible(bool(title))
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.valueChanged.connect(self._moved)
        lay.addLayout(head)
        lay.addWidget(self.slider)

    def _moved(self, v):
        val = self.lo + (self.hi - self.lo) * v / 1000
        if self.fmt == "int":
            val = round(val)
        self._show(val)
        self.changed.emit(self.key, val)

    def _show(self, val):
        if self.fmt == "pct":
            text = "%d%%" % round(val / self.hi * 100)
        elif self.fmt == "deg":
            text = "%d°" % round(val)
        elif self.fmt == "num2":
            text = "%.2f" % val
        elif self.fmt == "angle":
            text = "%.1f°" % val
        elif self.fmt == "int":
            text = "%d" % round(val)
        elif self.fmt == "nm":
            text = "Off" if val < 1 else "%d nm" % round(val)
        elif self.fmt == "shadow":
            text = "Off" if val < 0.05 else "%.1f" % val
        else:
            text = "%.1f" % val
        self.readout.setText(text)

    def set_value(self, val):
        self.slider.blockSignals(True)
        self.slider.setValue(round((val - self.lo) / (self.hi - self.lo) * 1000))
        self.slider.blockSignals(False)
        self._show(val)


class Section(QWidget):
    """A collapsible group of controls in a panel: a header that shows or hides them."""

    toggled = pyqtSignal(str, bool)

    def __init__(self, name, title, expanded):
        super().__init__()
        self.name, self.title = name, title
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        self.head = QPushButton()
        self.head.setObjectName("section")
        self.head.setCheckable(True)
        self.head.setChecked(expanded)
        self.head.toggled.connect(self._toggle)
        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(6, 0, 0, 6)
        lay.addWidget(self.head)
        lay.addWidget(self.body)
        self._show(expanded)

    def _show(self, on):
        self.head.setText(("▾  " if on else "▸  ") + self.title)
        self.body.setVisible(on)
        self.layout().activate()  # the panel measures the new size right away

    def _toggle(self, on):
        self._show(on)
        self.toggled.emit(self.name, on)


class Popup(QFrame):
    """Overlay panel: a header plus a body. When the body is taller than the preview it flows into
    side-by-side columns, as many as fit the preview's width, and scrolls beyond that.
    """

    COLUMN_WIDTH = 240  # least width of a column of controls
    COLUMN_GAP = 18

    def __init__(self, title, parent, reset=None):
        super().__init__(parent)
        self.setObjectName("popup")
        self.setVisible(False)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 4, 8)
        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 6, 0)
        t = QLabel(title)
        t.setObjectName("head")
        head.addWidget(t, 1)
        if reset:
            b = QPushButton("Reset")
            b.setObjectName("flat")
            b.clicked.connect(reset)
            head.addWidget(b)
        lay.addLayout(head)
        self.body = QWidget()
        self.body.setObjectName("popupBody")
        # Columns side by side, COLUMN_GAP apart (spacer items: a spacing set on their layout would be
        # inherited by every row inside the columns). Inside a vertical layout, so the rows keep the
        # style's vertical spacing, as before there were columns.
        outer = QVBoxLayout(self.body)
        outer.setContentsMargins(0, 0, 6, 0)
        row = self._row = QHBoxLayout()
        outer.addLayout(row)
        # the controls are added to the first column; fit() spreads them over the others
        self.columns = [QVBoxLayout()]
        row.addLayout(self.columns[0])
        self.body_layout = self.columns[0]
        self.scroll = QScrollArea()
        self.scroll.setObjectName("popupScroll")
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setWidget(self.body)
        self.scroll.viewport().setAutoFillBackground(False)
        lay.addWidget(self.scroll)
        self._head = head
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def fit(self, max_width, max_height, fill_width=False):
        """Size a single scrollable control column to the available panel space."""
        m = self.layout().contentsMargins()
        chrome = (
            m.top()
            + m.bottom()
            + self._head.sizeHint().height()
            + self.layout().spacing()
        )
        self._flow(1, max_height - chrome - 2)
        content = self.body.sizeHint()
        h = min(chrome + content.height() + 2, max_height)
        scrolling = h < chrome + content.height() + 2
        bar = self.scroll.verticalScrollBar().sizeHint().width() if scrolling else 0
        n = len(self.columns)
        width = max(
            content.width(), n * self.COLUMN_WIDTH + (n - 1) * self.COLUMN_GAP + 6
        )
        if fill_width:
            self.setMinimumWidth(0)
            self.setMaximumWidth(max_width)
            self.setFixedHeight(max(h, chrome + 40))
        else:
            self.setFixedSize(width + m.left() + m.right() + bar, max(h, chrome + 40))

    def _flow(self, most, height):
        """Spread the controls, in order, over the fewest columns (at most `most`) that fit
        `height`, as even as the controls allow. If `most` are not enough, they scroll.
        """
        items = []
        for column in self.columns:
            while column.count():
                item = column.takeAt(0)
                if (
                    item.spacerItem() is None
                ):  # the stretch ending each column is added again
                    items.append(item)
        gap = self.columns[0].spacing()
        sizes = [0 if i.isEmpty() else i.sizeHint().height() + gap for i in items]

        def split(limit):
            cols, used = [[]], 0
            for item, size in zip(items, sizes):
                if cols[-1] and used + size > limit + gap:
                    cols.append([])
                    used = 0
                cols[-1].append(item)
                used += size
            return cols

        # as many columns as it takes to fit (at most `most`), then evened out
        count = min(len(split(height)), most)
        limit = sum(sizes) / count
        while len(cols := split(limit)) > count:
            limit += max(gap, 1)
        row = self._row
        while len(self.columns) < len(cols):
            self.columns.append(QVBoxLayout())
            row.addSpacing(self.COLUMN_GAP)
            row.addLayout(self.columns[-1])
        while len(self.columns) > len(cols):
            column = self.columns.pop()
            row.removeItem(column)
            column.deleteLater()
            row.takeAt(row.count() - 1)  # its spacer
        for column, col_items in zip(self.columns, cols):
            for item in col_items:
                # addLayout / addWidget, not addItem: they make the column the parent again, from
                # which rows inherit their spacing
                if item.layout() is not None:
                    column.addLayout(item.layout())
                elif item.widget() is not None:
                    column.addWidget(item.widget())
                else:
                    column.addItem(item)
            column.addStretch(1)
        # the outer layouts cache their size hints: drop them, fit() measures right after this
        row.invalidate()
        self.body.layout().invalidate()


def popup(title, parent, reset=None):
    frame = Popup(title, parent, reset)
    return frame, frame.body_layout


# ---------------------------------------------------------------- docker
class ZPickerDocker(DockWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Z-Picker")
        root = QWidget()
        root.setObjectName("root")
        root.setStyleSheet(STYLE)
        self.setWidget(root)
        lay = QVBoxLayout(root)
        self.root_layout = lay
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.times = load_times()
        self.params = dict(scene.DEFAULTS)
        self.saved_setups, self.saved_rigs = {}, {}
        self.base = BASE_DEFAULT
        self.active, self.time_t, self.mode_name = 0, 0.2, "HSB"
        self.ui = {
            "time_bar": True,
            "icons": True,
            "light": 1,
            "channels": True,
            "sections": {},  # section name -> expanded
        }
        self._hue = 0.0
        self._busy = False
        self._load_state()

        self.param_sliders = {}
        self.switches = {}  # param key -> QCheckBox
        self.color_btns = {}  # param key -> swatch QPushButton

        # ---- toolbar
        bar = QFrame()
        bar.setObjectName("bar")
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(6, 3, 6, 3)
        bl.setSpacing(2)
        self.btn_mat = tool_button("material", "Material (Principled BSDF)")
        self.btn_render = tool_button("world", "Render & world")
        self.btn_time = tool_button("time", "Time of day bar")
        self.btn_flat = tool_button("albedo", "Albedo view (unlit flat colour)")
        self.btn_channels = tool_button(
            "channels", "Show the colour sliders (HSB / RGB / LAB / CMYK / Hue Cube)"
        )
        self.btn_lights = tool_button("bulb", "Lights")
        self.btn_shape = tool_button("globe", "Select shape")
        self.btn_presets = QPushButton("PRESETS")
        self.btn_presets.setCheckable(True)
        for b in (
            self.btn_mat,
            self.btn_render,
            self.btn_time,
            self.btn_flat,
            self.btn_channels,
        ):
            bl.addWidget(b)
        bl.addStretch(1)
        for b in (self.btn_lights, self.btn_shape, self.btn_presets):
            bl.addWidget(b)
        lay.addWidget(bar)

        # ---- preview and controls live beside each other; opening a panel resizes the preview
        # instead of laying a translucent popup over the shape.
        content = QWidget()
        self.content_widget = content
        content_row = QHBoxLayout(content)
        self.content_row = content_row
        content_row.setContentsMargins(0, 0, 0, 0)
        content_row.setSpacing(0)
        self.view = RenderView()
        self.view.markerPressed.connect(self._select_light)
        self.view.markerDragged.connect(self._on_marker_drag)
        self.view.released.connect(lambda: self._schedule())
        self.view.picked.connect(self._on_pick)
        content_row.addWidget(self.view, 1)
        self.control_panel = QFrame()
        self.control_panel.setObjectName("controlpanel")
        self.control_panel.setFixedWidth(280)
        self.control_panel.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.control_layout = QVBoxLayout(self.control_panel)
        self.control_layout.setContentsMargins(4, 4, 4, 4)
        self.control_layout.setSpacing(0)
        self.control_panel.setVisible(False)
        self._compact_layout = None
        content_row.addWidget(self.control_panel)
        lay.addWidget(content, 1)
        self._build_material_popup()
        self._build_render_popup()
        self._build_lights_popup()
        self._build_shape_popup()
        self._build_presets_popup()
        self._build_time_bar()
        self.popups = {
            self.btn_mat: self.mat_popup,
            self.btn_render: self.render_popup,
            self.btn_lights: self.lights_popup,
            self.btn_shape: self.shape_popup,
            self.btn_presets: self.presets_popup,
        }
        for btn in self.popups:
            btn.clicked.connect(lambda _=False, b=btn: self._toggle_popup(b))
        self.btn_time.setChecked(self.ui["time_bar"])
        self.btn_time.clicked.connect(self._toggle_time_bar)
        self.btn_flat.setChecked(bool(self.params["flat"]))
        self.btn_flat.clicked.connect(lambda on: self._set_param("flat", bool(on)))

        # ---- swatches
        sw = QHBoxLayout()
        sw.setContentsMargins(10, 8, 10, 4)
        self.sw_btns = []
        for i in range(len(SLOTS)):
            b = QPushButton()
            b.setFixedSize(30, 30)
            b.clicked.connect(lambda _=False, i=i: self._select_slot(i))
            self.sw_btns.append(b)
            sw.addWidget(b)
        sw.addStretch(1)
        self.eyedrop = QPushButton("From FG")
        self.eyedrop.setToolTip(
            "Copy Krita's foreground colour into the selected swatch"
        )
        self.eyedrop.clicked.connect(self._from_fg)
        self.preview = QPushButton()
        self.preview.setFixedSize(40, 30)
        self.preview.setToolTip("Send the selected colour to Krita's foreground")
        self.preview.clicked.connect(self._to_fg)
        sw.addWidget(self.eyedrop)
        sw.addWidget(self.preview)
        lay.addLayout(sw)

        # ---- colour panel
        head = QHBoxLayout()
        head.setContentsMargins(10, 4, 10, 0)
        self.caption = QLabel()
        self.caption.setObjectName("caption")
        self.hex = QLineEdit()
        self.hex.setMaximumWidth(78)
        self.hex.editingFinished.connect(self._on_hex)
        self.mode = QComboBox()
        self.mode.addItems(list(MODELS) + ["Hue Cube"])
        self.mode.setCurrentText(self.mode_name)
        self.mode.currentTextChanged.connect(self._on_mode)
        head.addWidget(self.caption, 1)
        head.addWidget(self.hex)
        head.addWidget(self.mode)
        lay.addLayout(head)

        self.stack = QStackedWidget()
        self.chan_page = QWidget()
        self.chan_lay = QVBoxLayout(self.chan_page)
        self.chan_lay.setContentsMargins(10, 4, 10, 4)
        self.cube = HueCube()
        self.cube.changed.connect(self._on_cube)
        cube_page = QWidget()
        cl = QVBoxLayout(cube_page)
        cl.setContentsMargins(10, 4, 10, 4)
        cl.addWidget(self.cube)
        self.stack.addWidget(self.chan_page)
        self.stack.addWidget(cube_page)
        lay.addWidget(self.stack)
        self.footer = QLabel()
        self.footer.setObjectName("mode")
        self.footer.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.footer.setContentsMargins(10, 2, 10, 4)
        lay.addWidget(self.footer)
        self.chan_widgets = []
        self._rebuild_channels()
        self.btn_channels.clicked.connect(self._toggle_channels)
        self._show_channels(self.ui["channels"])

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._render)
        self._sync_ui()
        self.time_bar.setVisible(self.ui["time_bar"])
        self._update_responsive_layout()
        self._schedule()

    def canvasChanged(self, canvas):
        pass  # required override; this docker doesn't depend on the canvas

    # ---------------------------------------------------------------- panels
    def _register_overlay(self, widget, anchor):
        if isinstance(widget, Popup):
            self.control_layout.addWidget(widget, 1)
        else:
            self.view.overlays.append((widget, anchor))

    def _build_material_popup(self):
        self.mat_popup, pl = popup("MATERIAL", self.control_panel, self._reset_material)
        row = QHBoxLayout()
        label = QLabel("BASE COLOR")
        label.setObjectName("head")
        self.base_btn = QPushButton()
        self.base_btn.setFixedSize(42, 18)
        self.base_btn.setToolTip(
            "The picked colour: click to edit it with the colour sliders"
        )
        self.base_btn.clicked.connect(lambda: self._select_slot(0))
        row.addWidget(label, 1)
        row.addWidget(self.base_btn)
        pl.addLayout(row)
        harmony_head = QLabel("COLOR HARMONY · CLICK TO PICK")
        harmony_head.setObjectName("head")
        pl.addWidget(harmony_head)
        harmony = QHBoxLayout()
        harmony.setSpacing(6)
        self.harmony_btns = []
        harmonies = (
            ("Analogous −30°", -1 / 12),
            ("Triadic −120°", -1 / 3),
            ("Complementary", 0.5),
            ("Triadic +120°", 1 / 3),
            ("Analogous +30°", 1 / 12),
        )
        for name, offset in harmonies:
            button = QPushButton()
            button.setFixedSize(30, 26)
            button.setObjectName("flat")
            button.setToolTip(name)
            button.setAccessibleName(name)
            button.clicked.connect(
                lambda _=False, offset=offset: self._pick_harmony(offset)
            )
            self.harmony_btns.append((button, offset))
            harmony.addWidget(button)
        harmony.addStretch(1)
        pl.addLayout(harmony)
        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("QUICK MATERIAL"))
        self.material_preset_box = QComboBox()
        self.material_preset_box.addItems(MATERIAL_PRESETS)
        self.material_preset_box.setToolTip("Choose and apply a material preset")
        self.material_preset_box.activated.connect(
            lambda index: self._apply_material_preset(
                self.material_preset_box.itemText(index)
            )
        )
        preset_row.addWidget(self.material_preset_box, 1)
        pl.addLayout(preset_row)
        self._add_rows(pl, MATERIAL_TOP)
        self._add_sections(pl, MATERIAL_SECTIONS)
        self._register_overlay(self.mat_popup, "left")

    def _build_presets_popup(self):
        self.presets_popup, pl = popup("PRESETS", self.control_panel)
        tabs = QTabWidget()

        setup_page = QWidget()
        setup_layout = QVBoxLayout(setup_page)
        setup_layout.setContentsMargins(4, 8, 4, 4)
        setup_layout.setSpacing(6)
        setup_description = QLabel("Color, material, world, lights and time")
        setup_description.setWordWrap(True)
        setup_layout.addWidget(setup_description)
        setup_name_row = QHBoxLayout()
        self.setup_name = QLineEdit()
        self.setup_name.setPlaceholderText("New setup name")
        save_setup = QPushButton("SAVE CURRENT SETUP")
        save_setup.clicked.connect(self._save_setup)
        setup_name_row.addWidget(self.setup_name)
        setup_layout.addLayout(setup_name_row)
        setup_layout.addWidget(save_setup)
        setup_row = QHBoxLayout()
        self.setup_box = QComboBox()
        load_setup = QPushButton("LOAD")
        delete_setup = QPushButton("DELETE")
        load_setup.clicked.connect(self._load_setup)
        delete_setup.clicked.connect(self._delete_setup)
        setup_row.addWidget(self.setup_box, 1)
        setup_row.addWidget(load_setup)
        setup_row.addWidget(delete_setup)
        setup_layout.addLayout(setup_row)
        tabs.addTab(setup_page, "SETUPS")

        rig_page = QWidget()
        rig_layout = QVBoxLayout(rig_page)
        rig_layout.setContentsMargins(4, 8, 4, 4)
        rig_layout.setSpacing(6)
        rig_description = QLabel("Light positions, colors, powers and options only")
        rig_description.setWordWrap(True)
        rig_layout.addWidget(rig_description)
        rig_name_row = QHBoxLayout()
        self.rig_name = QLineEdit()
        self.rig_name.setPlaceholderText("New light rig name")
        save_rig = QPushButton("SAVE CURRENT RIG")
        save_rig.clicked.connect(self._save_rig)
        rig_name_row.addWidget(self.rig_name)
        rig_layout.addLayout(rig_name_row)
        rig_layout.addWidget(save_rig)
        rig_row = QHBoxLayout()
        self.rig_box = QComboBox()
        load_rig = QPushButton("LOAD")
        delete_rig = QPushButton("DELETE")
        load_rig.clicked.connect(self._load_rig)
        delete_rig.clicked.connect(self._delete_rig)
        rig_row.addWidget(self.rig_box, 1)
        rig_row.addWidget(load_rig)
        rig_row.addWidget(delete_rig)
        rig_layout.addLayout(rig_row)
        tabs.addTab(rig_page, "LIGHT RIGS")
        pl.addWidget(tabs)

        files = QHBoxLayout()
        export = QPushButton("EXPORT")
        load = QPushButton("IMPORT")
        export.clicked.connect(self._export_presets)
        load.clicked.connect(self._import_presets)
        files.addWidget(export)
        files.addWidget(load)
        pl.addLayout(files)
        self._refresh_preset_lists()
        self._register_overlay(self.presets_popup, "right")

    def _build_render_popup(self):
        self.render_popup, pl = popup(
            "RENDER & WORLD", self.control_panel, self._reset_render
        )
        self._add_sections(pl, RENDER_SECTIONS)
        self._register_overlay(self.render_popup, "left")

    def _add_sections(self, layout, sections):
        sections_ui = self.ui.setdefault("sections", {})
        for name, title, rows in sections:
            sec = Section(name, title, sections_ui.get(name, name in SECTIONS_OPEN))
            sec.toggled.connect(self._on_section)
            self._add_rows(sec.body_layout, rows)
            layout.addWidget(sec)

    def _on_section(self, name, on):
        self.ui["sections"][name] = on
        self.view.layout_overlays()
        self._save_state()

    def _add_rows(self, layout, rows):
        """Add panel rows (see MATERIAL_TOP) to `layout`."""
        for row in rows:
            if row[0] == "switch":
                self._add_switch(layout, row[1], row[2])
            elif row[0] == "color":
                self._add_color(layout, row[1], row[2])
            elif row[0] == "tonemap":
                self._add_tonemap(layout)
            elif row[0] == "distribution":
                self._add_distribution(layout)
            elif row[0] == "hdri":
                self._add_hdri(layout)
            else:
                key, title, fmt = row
                ps = ParamSlider(key, title, fmt)
                ps.setToolTip(TIPS.get(key, ""))
                ps.changed.connect(lambda k, v: self._set_param(k, v))
                self.param_sliders[key] = ps
                layout.addWidget(ps)

    def _add_switch(self, layout, key, title):
        row = QHBoxLayout()
        label = QLabel(title)
        label.setObjectName("head")
        sw = QCheckBox()
        sw.setToolTip(TIPS.get(key, ""))
        sw.toggled.connect(lambda on: self._set_param(key, bool(on)))
        self.switches[key] = sw
        row.addWidget(label, 1)
        row.addWidget(sw)
        layout.addLayout(row)

    def _add_color(self, layout, key, title):
        row = QHBoxLayout()
        label = QLabel(title)
        label.setObjectName("head")
        btn = QPushButton()
        btn.setFixedSize(42, 18)
        btn.setToolTip(TIPS.get(key, ""))
        btn.clicked.connect(lambda: self._pick_param_color(key))
        self.color_btns[key] = btn
        row.addWidget(label, 1)
        if scene.DEFAULTS[key] == "":  # "" = the base colour
            base = QPushButton("Base")
            base.setObjectName("chip")
            base.setCheckable(True)
            base.setToolTip("Use the base colour")
            base.clicked.connect(
                lambda on: self._set_param(key, "" if on else self.base)
            )
            self.color_btns[key + "/base"] = base
            row.addWidget(base)
        row.addWidget(btn)
        layout.addLayout(row)

    def _add_tonemap(self, layout):
        row = QHBoxLayout()
        label = QLabel("TONE MAPPING")
        label.setObjectName("head")
        self.tone_box = QComboBox()
        for name in scene.TONEMAPS:
            self.tone_box.addItem(TONEMAP_LABELS[name], name)
        self.tone_box.setToolTip(
            "How bright light is fitted to the screen. AgX and ACES are filmic: highlights fade\n"
            "to white smoothly and very bright colours don't shift hue."
        )
        self.tone_box.currentIndexChanged.connect(
            lambda i: self._set_param("tonemap", self.tone_box.itemData(i))
        )
        row.addWidget(label, 1)
        row.addWidget(self.tone_box)
        layout.addLayout(row)

    def _add_distribution(self, layout):
        row = QHBoxLayout()
        label = QLabel("DISTRIBUTION")
        label.setObjectName("head")
        self.distribution_box = QComboBox()
        self.distribution_box.addItem("GGX", scene.SPEC_DISTRIBUTIONS[0])
        self.distribution_box.addItem("Multiscatter GGX", scene.SPEC_DISTRIBUTIONS[1])
        self.distribution_box.setToolTip(TIPS["spec_distribution"])
        self.distribution_box.currentIndexChanged.connect(
            lambda i: self._set_param(
                "spec_distribution", self.distribution_box.itemData(i)
            )
        )
        row.addWidget(label, 1)
        row.addWidget(self.distribution_box)
        layout.addLayout(row)

    def _add_hdri(self, layout):
        row = QHBoxLayout()
        label = QLabel("HDRI")
        label.setObjectName("head")
        self.hdri_label = QLabel()
        self.hdri_label.setObjectName("caption")
        load = QPushButton("Load…")
        load.setToolTip(
            "Light the scene with an environment image (Radiance .hdr, equirectangular):\n"
            "it replaces the sky colours in the background, ambient light and reflections."
        )
        load.clicked.connect(self._load_hdri)
        clear = QPushButton("✕")
        clear.setFixedWidth(26)
        clear.setToolTip("Back to the sky colours")
        clear.clicked.connect(lambda: self._set_param("hdri", ""))
        row.addWidget(label)
        row.addWidget(self.hdri_label, 1)
        row.addWidget(load)
        row.addWidget(clear)
        layout.addLayout(row)

    def _load_hdri(self):
        start = os.path.dirname(self.params["hdri"]) if self.params["hdri"] else ""
        path, _ = QFileDialog.getOpenFileName(
            self, "Load HDRI", start, "Radiance HDR (*.hdr *.pic);;All files (*)"
        )
        if path:
            self._set_param("hdri", path)

    def _reset_material(self):
        self._reset(
            MATERIAL_TOP + sum((rows for _n, _t, rows in MATERIAL_SECTIONS), ())
        )

    def _reset_render(self):
        self._reset(sum((rows for _n, _t, rows in RENDER_SECTIONS), ()))

    def _reset(self, rows):
        """Set the params of panel `rows` back to their defaults."""
        for (
            row
        ) in rows:  # sliders, ("tonemap",) and ("hdri",) start with their param's key
            key = row[1] if row[0] in ("switch", "color") else row[0]
            self.params[key] = scene.DEFAULTS[key]
        self._sync_ui()
        self._schedule()

    def _build_lights_popup(self):
        self.lights_popup, pl = popup("LIGHTS", self.control_panel)
        tabs = QHBoxLayout()
        tabs.setSpacing(3)
        self.light_tabs = []
        for n, light in enumerate(scene.LIGHT_DEFAULTS, 1):
            b = QPushButton(light["name"].upper())
            b.setToolTip("Light %d · %s" % (n, light["name"]))
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, n=n: self._select_light(n))
            self.light_tabs.append(b)
            tabs.addWidget(b)
        pl.addLayout(tabs)

        head = QHBoxLayout()
        self.light_title = QLabel()
        self.light_color = QPushButton()
        self.light_color.setFixedSize(26, 18)
        self.light_color.setToolTip("Light colour")
        self.light_color.clicked.connect(
            lambda: self._pick_param_color(self._lk("color"))
        )
        self.light_on = QCheckBox()
        self.light_on.setToolTip("Light on/off")
        self.light_on.toggled.connect(
            lambda on: self._set_param(self._lk("on"), bool(on))
        )
        head.addWidget(self.light_title, 1)
        head.addWidget(self.light_color)
        head.addWidget(self.light_on)
        pl.addLayout(head)

        self.compass = LightCompass()
        self.compass.setToolTip(
            "Drag to aim the selected light. Centre = overhead, ring = horizon, edge = below."
        )
        self.compass.changed.connect(self._on_compass)
        pl.addWidget(self.compass)

        self.light_sliders = {}
        for field, title, fmt in LIGHT_SLIDERS:
            ps = ParamSlider(scene.lkey(1, field), title, fmt)
            ps.changed.connect(lambda k, v: self._set_param(k, v))
            self.light_sliders[field] = ps
            pl.addWidget(ps)

        row = QHBoxLayout()
        row.addWidget(QLabel("Show icons on preview"), 1)
        self.icons_sw = QCheckBox()
        self.icons_sw.toggled.connect(self._on_icons)
        row.addWidget(self.icons_sw)
        pl.addLayout(row)
        self._register_overlay(self.lights_popup, "right")

    def _lk(self, field):
        return scene.lkey(self.ui["light"], field)

    def _select_light(self, n):
        self.ui["light"] = n
        for field, ps in self.light_sliders.items():
            ps.key = scene.lkey(n, field)
        self._sync_ui()
        self._update_markers()
        self.view.update()
        self._save_state()

    def _on_compass(self, az, el):
        self.params[self._lk("az")] = az
        self.params[self._lk("el")] = el
        self._sync_ui()
        self._schedule()

    def _build_shape_popup(self):
        self.shape_popup, pl = popup("SELECT SHAPE", self.control_panel)
        self.shape_btns = {}
        for s in scene.SHAPES:
            b = QPushButton(shape_label(s))
            b.clicked.connect(lambda _=False, s=s: self._set_shape(s))
            self.shape_btns[s] = b
            pl.addWidget(b)
        self._add_switch(pl, "faceted", "FLAT FACES")
        self.switches["faceted"].setToolTip(
            "Shade each triangle with its own flat normal (low-poly look) instead of smoothly"
        )
        ps = ParamSlider("rotation", "ROTATION", "deg")
        ps.setToolTip("Turn the shapes about the vertical axis")
        ps.changed.connect(lambda k, v: self._set_param(k, v))
        self.param_sliders["rotation"] = ps
        pl.addWidget(ps)
        self._register_overlay(self.shape_popup, "right")

    def _build_time_bar(self):
        self.time_bar = QFrame(self.widget())
        self.time_bar.setObjectName("timebar")
        tl = QVBoxLayout(self.time_bar)
        tl.setContentsMargins(8, 4, 8, 6)
        tl.setSpacing(0)
        labels = TimeLabels(self.times)
        labels.picked.connect(self._on_time)
        self.time_slider = GradientSlider(
            lambda: [
                QColor(c)
                for c in ("#ffb070", "#7fc8ff", "#ffc070", "#ff6a30", "#3a4aa0")
            ]
        )
        self.time_slider.valueChanged.connect(self._on_time)
        tl.addWidget(labels)
        tl.addWidget(self.time_slider)
        self.time_bar.setVisible(True)
        self.root_layout.addWidget(self.time_bar)

    def _toggle_popup(self, btn):
        for b, pop in self.popups.items():
            on = b is btn and btn.isChecked()
            b.setChecked(on)
            pop.setVisible(on)
        self.control_panel.setVisible(any(b.isChecked() for b in self.popups))
        self._update_responsive_layout()
        if self.control_panel.isVisible():
            self.control_layout.activate()
            self._fit_control_popup()
        self.view.layout_overlays()
        self.view.updateGeometry()

    def _fit_control_popup(self):
        for popup_widget in self.popups.values():
            if popup_widget.isVisible():
                height = max(self.control_panel.height() - 8, 120)
                popup_widget.fit(
                    max(self.control_panel.width() - 8, Popup.COLUMN_WIDTH),
                    height,
                    fill_width=bool(self._compact_layout),
                )
                if not self._compact_layout:
                    popup_widget.setFixedWidth(
                        max(self.control_panel.width() - 8, 240)
                    )
                popup_widget.setFixedHeight(height)
                break

    def _update_responsive_layout(self):
        width = self.width()
        if self._compact_layout is None:
            compact = width < 680
        elif self._compact_layout:
            compact = width < 720
        else:
            compact = width < 620
        if compact != self._compact_layout:
            direction = (
                QBoxLayout.Direction.TopToBottom
                if compact
                else QBoxLayout.Direction.LeftToRight
            )
            self.content_row.setDirection(direction)
            self._compact_layout = compact
        if compact:
            self.control_panel.setMinimumWidth(0)
            self.control_panel.setMaximumWidth(16777215)
            self.control_panel.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
            )
            if self.control_panel.height() != 170:
                self.control_panel.setFixedHeight(170)
        else:
            self.control_panel.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
            )
            if self.control_panel.width() != 280:
                self.control_panel.setFixedWidth(280)
            if self.control_panel.maximumHeight() != 16777215:
                self.control_panel.setMinimumHeight(0)
                self.control_panel.setMaximumHeight(16777215)
        self.content_row.activate()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "control_panel"):
            self._update_responsive_layout()
            if self.control_panel.isVisible():
                self.control_layout.activate()
                self._fit_control_popup()

    def _toggle_time_bar(self, on):
        self.ui["time_bar"] = bool(on)
        self.time_bar.setVisible(bool(on))
        self._save_state()

    def _toggle_channels(self, on):
        self.ui["channels"] = bool(on)
        self._show_channels(bool(on))
        self._save_state()

    def _show_channels(self, on):
        """Show/hide the colour model picker, its sliders and the footer (swatches and hex stay)."""
        for widget in (self.mode, self.stack, self.footer):
            widget.setVisible(on)

    def _on_icons(self, on):
        if not self._busy:
            self.ui["icons"] = bool(on)
            self._update_markers()
            self.view.update()
            self._save_state()

    # ---------------------------------------------------------------- state
    def _load_state(self):
        krita = Krita.instance()
        saved = krita.readSetting(
            SETTINGS_GROUP, SETTINGS_KEY, ""
        ) or krita.readSetting(*LEGACY_SETTINGS, "")
        try:
            s = json.loads(saved or "{}")
        except ValueError:
            s = {}
        saved_params = dict(s.get("params", {}))
        old_radius = saved_params.get("sss_radius")
        if isinstance(old_radius, (int, float)):
            saved_params.pop("sss_radius", None)
            saved_params["sss_scale"] = old_radius
        self.params.update(
            {k: v for k, v in saved_params.items() if k in scene.DEFAULTS}
        )
        setups = s.get("setups", {})
        rigs = s.get("light_rigs", {})
        self.saved_setups = setups if isinstance(setups, dict) else {}
        self.saved_rigs = rigs if isinstance(rigs, dict) else {}
        if self.params["spec_distribution"] not in scene.SPEC_DISTRIBUTIONS:
            self.params["spec_distribution"] = scene.DEFAULTS["spec_distribution"]
        # a shape saved before it was removed
        if self.params["shape"] not in scene.SHAPES:
            self.params["shape"] = scene.DEFAULTS["shape"]
        self.base = s.get("base", self.base)
        self.active = min(s.get("active", 0), len(SLOTS) - 1)
        self.time_t = s.get("time", self.time_t)
        self.mode_name = s.get("mode", self.mode_name)
        self.ui.update(s.get("ui", {}))

    def _save_state(self):
        Krita.instance().writeSetting(
            SETTINGS_GROUP,
            SETTINGS_KEY,
            json.dumps(
                {
                    "params": self.params,
                    "base": self.base,
                    "active": self.active,
                    "time": self.time_t,
                    "mode": self.mode.currentText(),
                    "ui": self.ui,
                    "setups": self.saved_setups,
                    "light_rigs": self.saved_rigs,
                }
            ),
        )

    def _slot_color(self, i=None):
        key = SLOTS[self.active if i is None else i][0]
        return QColor(self.base if key == "base" else self.params[key])

    def _set_slot_color(self, qc):
        key = SLOTS[self.active][0]
        if key == "base":
            self.base = qc.name()
        else:
            self.params[key] = qc.name()
        self._sync_ui()
        self._schedule()

    # ---------------------------------------------------------------- ui sync
    def _sync_ui(self):
        self._busy = True
        for key, ps in self.param_sliders.items():
            ps.set_value(self.params[key])
        self._sync_lights()
        for key, sw in self.switches.items():
            sw.setChecked(bool(self.params[key]))
        for key, btn in self.color_btns.items():
            if key.endswith("/base"):
                btn.setChecked(self.params[key[:-5]] == "")
            else:
                color = self.params[key] or self.base
                btn.setStyleSheet("background:%s; border:1px solid #111;" % color)
        self.base_btn.setStyleSheet("background:%s; border:1px solid #111;" % self.base)
        harmony_color = self._slot_color()
        hh, hs, hv, _ = harmony_color.getHsvF()
        hh = max(hh, 0.0)
        for button, offset in self.harmony_btns:
            color = QColor.fromHsvF((hh + offset) % 1.0, hs, hv)
            button.setStyleSheet("background:%s; border:1px solid #111;" % color.name())
        tone = self.tone_box.findData(self.params["tonemap"])
        self.tone_box.setCurrentIndex(max(tone, 0))
        distribution = self.distribution_box.findData(self.params["spec_distribution"])
        self.distribution_box.setCurrentIndex(max(distribution, 0))
        self.btn_channels.setChecked(self.ui["channels"])
        name = os.path.basename(self.params["hdri"])
        self.hdri_label.setText(name or "sky colours")
        self.hdri_label.setToolTip(self.params["hdri"])
        self.time_slider.setValue(self.time_t)
        self.icons_sw.setChecked(self.ui["icons"])
        self.btn_flat.setChecked(bool(self.params["flat"]))
        for s, b in self.shape_btns.items():
            b.setText(("● " if s == self.params["shape"] else "   ") + shape_label(s))
        for i, b in enumerate(self.sw_btns):
            ring = "3px solid #ffffff" if i == self.active else "2px solid #111111"
            b.setStyleSheet(
                "background:%s; border:%s; border-radius:15px;"
                % (self._slot_color(i).name(), ring)
            )
        c = self._slot_color()
        self.preview.setStyleSheet("background:%s; border:1px solid #111;" % c.name())
        self.hex.setText(c.name())
        self.caption.setText(SLOTS[self.active][1])
        self.footer.setText(SLOTS[self.active][2])
        h, s, v = self._hsv(c)
        self.cube.set_hsv(h, s, v)
        if self.mode.currentText() != "Hue Cube":
            vals = self._vals(c)
            for (sl, spin), val, (lo, hi) in zip(
                self.chan_widgets, vals, self.model.ranges
            ):
                sl.setValue((val - lo) / (hi - lo))
                spin.setValue(val)
        self._busy = False

    def _sync_lights(self):
        p, sel = self.params, self.ui["light"]
        for n, b in enumerate(self.light_tabs, 1):
            b.setChecked(n == sel)
            on = p[scene.lkey(n, "on")]
            b.setStyleSheet(
                "border-bottom:3px solid %s; %s"
                % (
                    p[scene.lkey(n, "color")] if on else "#444",
                    "background:#2a3a4c;" if n == sel else "",
                )
            )
        self.light_title.setText(
            "Light %d - %s" % (sel, scene.LIGHT_DEFAULTS[sel - 1]["name"])
        )
        self.light_color.setStyleSheet(
            "background:%s; border:1px solid #111;" % p[self._lk("color")]
        )
        self.light_on.setChecked(bool(p[self._lk("on")]))
        for field, ps in self.light_sliders.items():
            ps.key = self._lk(field)
            ps.set_value(p[ps.key])
        self.compass.selected = sel
        self.compass.lights = [
            (
                n,
                p[scene.lkey(n, "az")],
                p[scene.lkey(n, "el")],
                p[scene.lkey(n, "color")],
                p[scene.lkey(n, "on")],
            )
            for n in range(1, scene.LIGHT_COUNT + 1)
        ]
        self.compass.update()

    def _hsv(self, c):
        h, s, v = c.hueF(), c.saturationF(), c.valueF()
        if s > 1e-3 and v > 1e-3 and h >= 0:
            self._hue = h
        return self._hue, s, v

    def _vals(self, c):
        vals = list(self.model.to_vals(c.redF(), c.greenF(), c.blueF()))
        if self.model is MODELS["HSB"]:
            vals[0] = self._hsv(c)[0] * 360
        return vals

    def _on_mode(self, name):
        self._rebuild_channels()
        self._save_state()

    def _pick_harmony(self, offset):
        color = self._slot_color()
        hue, sat, val, _ = color.getHsvF()
        color = QColor.fromHsvF((max(hue, 0.0) + offset) % 1.0, sat, val)
        self._set_slot_color(color)
        self._set_krita_fg(color)

    def _apply_material_preset(self, name):
        for key in MATERIAL_KEYS:
            self.params[key] = scene.DEFAULTS[key]
        self.params.update(MATERIAL_PRESETS[name])
        self._sync_ui()
        self._schedule()

    def _refresh_preset_lists(self):
        if not hasattr(self, "setup_box"):
            return
        for box, values in (
            (self.setup_box, self.saved_setups),
            (self.rig_box, self.saved_rigs),
        ):
            current = box.currentText()
            box.clear()
            box.addItems(sorted(values))
            if current:
                index = box.findText(current)
                if index >= 0:
                    box.setCurrentIndex(index)

    def _preset_name(self):
        return self.setup_name.text().strip()

    def _save_setup(self):
        name = self._preset_name()
        if not name:
            return
        self.saved_setups[name] = {
            "params": dict(self.params),
            "base": self.base,
            "time": self.time_t,
        }
        self._refresh_preset_lists()
        self.setup_box.setCurrentText(name)
        self._save_state()

    def _load_setup(self):
        setup = self.saved_setups.get(self.setup_box.currentText())
        if not isinstance(setup, dict):
            return
        values = setup.get("params", {})
        if not isinstance(values, dict):
            return
        self.params = dict(scene.DEFAULTS)
        self.params.update({k: v for k, v in values.items() if k in scene.DEFAULTS})
        if self.params["shape"] not in scene.SHAPES:
            self.params["shape"] = scene.DEFAULTS["shape"]
        if self.params["spec_distribution"] not in scene.SPEC_DISTRIBUTIONS:
            self.params["spec_distribution"] = scene.DEFAULTS["spec_distribution"]
        self.base = setup.get("base", self.base)
        self.time_t = min(max(float(setup.get("time", self.time_t)), 0.0), 1.0)
        self._sync_ui()
        self._schedule()

    def _delete_setup(self):
        self.saved_setups.pop(self.setup_box.currentText(), None)
        self._refresh_preset_lists()
        self._save_state()

    def _save_rig(self):
        name = self.rig_name.text().strip()
        if not name:
            return
        self.saved_rigs[name] = {
            k: v
            for k, v in self.params.items()
            if k.startswith("l") and k[1:2].isdigit()
        }
        self._refresh_preset_lists()
        self.rig_box.setCurrentText(name)
        self._save_state()

    def _load_rig(self):
        rig = self.saved_rigs.get(self.rig_box.currentText(), {})
        self.params.update(
            {
                k: v
                for k, v in rig.items()
                if k in scene.DEFAULTS and k.startswith("l") and k[1:2].isdigit()
            }
        )
        self._sync_ui()
        self._schedule()

    def _delete_rig(self):
        self.saved_rigs.pop(self.rig_box.currentText(), None)
        self._refresh_preset_lists()
        self._save_state()

    def _export_presets(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Z-Picker presets", "zpicker-presets.json", "JSON (*.json)"
        )
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(
                    {"setups": self.saved_setups, "light_rigs": self.saved_rigs},
                    fh,
                    indent=2,
                )

    def _import_presets(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Import Z-Picker presets", "", "JSON (*.json)"
        )
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        setups, rigs = data.get("setups", {}), data.get("light_rigs", {})
        if isinstance(setups, dict):
            self.saved_setups.update(
                {str(k): v for k, v in setups.items() if isinstance(v, dict)}
            )
        if isinstance(rigs, dict):
            self.saved_rigs.update(
                {str(k): v for k, v in rigs.items() if isinstance(v, dict)}
            )
        self._refresh_preset_lists()
        self._save_state()

    def _rebuild_channels(self):
        name = self.mode.currentText()
        self.stack.setCurrentIndex(1 if name == "Hue Cube" else 0)
        while self.chan_lay.count():
            item = self.chan_lay.takeAt(0)
            if item.layout():
                while item.layout().count():
                    w = item.layout().takeAt(0).widget()
                    if w:
                        w.deleteLater()
        self.chan_widgets = []
        if name != "Hue Cube":
            self.model = MODELS[name]
            for i, (label, (lo, hi)) in enumerate(
                zip(self.model.names, self.model.ranges)
            ):
                row = QHBoxLayout()
                sl = GradientSlider(lambda i=i: self._channel_stops(i))
                sl.valueChanged.connect(lambda u, i=i: self._on_channel(i, u))
                spin = QDoubleSpinBox()
                spin.setRange(lo, hi)
                spin.setDecimals(0)
                spin.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
                spin.setFixedWidth(52)
                spin.valueChanged.connect(lambda v, i=i: self._on_spin(i, v))
                self.chan_widgets.append((sl, spin))
                row.addWidget(QLabel(label))
                row.addWidget(sl, 1)
                row.addWidget(spin)
                self.chan_lay.addLayout(row)
        self._sync_ui()

    def _channel_stops(self, i):
        vals = self._vals(self._slot_color())
        lo, hi = self.model.ranges[i]
        if self.model is MODELS["HSB"] and i == 0:
            vals[1], vals[2] = 100, 100
        out = []
        for k in range(9):
            vals[i] = lo + (hi - lo) * k / 8
            r, g, b = (min(max(x, 0.0), 1.0) for x in self.model.from_vals(*vals))
            out.append(QColor.fromRgbF(r, g, b))
        return out

    # ---------------------------------------------------------------- colour events
    def _apply_vals(self, vals):
        r, g, b = (min(max(x, 0.0), 1.0) for x in self.model.from_vals(*vals))
        self._set_slot_color(QColor.fromRgbF(r, g, b))

    def _on_channel(self, i, u):
        if self._busy:
            return
        vals = self._vals(self._slot_color())
        lo, hi = self.model.ranges[i]
        vals[i] = lo + (hi - lo) * u
        if self.model is MODELS["HSB"] and i == 0:
            self._hue = vals[0] / 360
        self._apply_vals(vals)

    def _on_spin(self, i, v):
        if self._busy:
            return
        vals = self._vals(self._slot_color())
        vals[i] = v
        if self.model is MODELS["HSB"] and i == 0:
            self._hue = v / 360
        self._apply_vals(vals)

    def _on_cube(self, h, s, v):
        self._hue = h
        self._set_slot_color(QColor.fromHsvF(h, s, v))

    def _on_hex(self):
        qc = QColor(self.hex.text().strip())
        if qc.isValid():
            self._set_slot_color(qc)

    def _select_slot(self, i):
        self.active = i
        self._sync_ui()
        self._save_state()

    # ---------------------------------------------------------------- param events
    def _set_param(self, key, value):
        if self._busy:
            return
        self.params[key] = value
        self._sync_ui()
        self._schedule()

    def _set_shape(self, shape):
        self._set_param("shape", shape)

    def _pick_param_color(self, key):
        start = QColor(self.params[key] or self.base)  # "" = the base colour
        qc = QColorDialog.getColor(start, self, key)
        if qc.isValid():
            self._set_param(key, qc.name())

    def _on_time(self, t):
        self.time_t = t
        self.params.update(time_params(self.times, t))
        self._sync_ui()
        self._schedule()

    def _on_marker_drag(self, n, x, y):
        _mx, _my, behind = light_marker(
            self.params[scene.lkey(n, "az")], self.params[scene.lkey(n, "el")]
        )
        self.params[scene.lkey(n, "az")] = marker_to_az(x, behind)
        self.params[scene.lkey(n, "el")] = y_to_el(y)
        self._sync_ui()
        self._schedule()

    def _on_pick(self, qc):
        self._set_krita_fg(qc)

    # ---------------------------------------------------------------- krita sync
    def _view(self):
        w = Krita.instance().activeWindow()
        return (
            w.activeView()
            if w and w.activeView() and w.activeView().document()
            else None
        )

    def _from_fg(self):
        v = self._view()
        if v:
            self._set_slot_color(v.foregroundColor().colorForCanvas(v.canvas()))

    def _to_fg(self):
        self._set_krita_fg(self._slot_color())

    def _set_krita_fg(self, qc):
        v = self._view()
        if v:
            from krita import ManagedColor

            v.setForeGroundColor(ManagedColor.fromQColor(qc, v.canvas()))

    # ---------------------------------------------------------------- render
    def _schedule(self):
        """Redraw once the current batch of changes is done (one redraw per event-loop pass)."""
        self._timer.start(0)
        self._save_state()

    def _update_markers(self):
        p = self.params
        m = []
        if self.ui["icons"]:
            for n in range(1, scene.LIGHT_COUNT + 1):
                x, y, behind = light_marker(
                    p[scene.lkey(n, "az")], p[scene.lkey(n, "el")]
                )
                m.append(
                    (
                        n,
                        x,
                        y,
                        p[scene.lkey(n, "color")],
                        p[scene.lkey(n, "on")],
                        behind,
                    )
                )
        self.view.markers = m
        self.view.selected = self.ui["light"]

    def _render(self):
        self.view.set_scene(dict(self.params), self.base)
        self._update_markers()
        self.view.layout_overlays()
        self.view.update()
