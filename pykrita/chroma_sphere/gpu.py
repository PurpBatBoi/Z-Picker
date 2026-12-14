"""GPU path: the same scene as renderer.py as a GLSL fragment shader. `GpuScene` draws with the
current context of the preview's QOpenGLWidget, so Qt owns all context switching (Krita's canvas is a
QOpenGLWidget too). Creating it raises if the context can't run the shader; the docker then falls back
to the numpy renderer."""

import math
from pathlib import Path

import numpy as np

from PyQt5.QtGui import (
    QOpenGLFramebufferObject,
    QOpenGLFramebufferObjectFormat,
    QOpenGLShader,
    QOpenGLShaderProgram,
    QOpenGLVersionProfile,
    QOpenGLVertexArrayObject,
    QSurfaceFormat,
    QVector2D,
    QVector3D,
    QVector4D,
)

from . import renderer as R

GL_COLOR_BUFFER_BIT, GL_TRIANGLES, GL_BLEND, GL_ONE = 0x4000, 0x0004, 0x0BE2, 1
GL_TEXTURE_2D, GL_TEXTURE0, GL_RGBA32F = 0x0DE1, 0x84C0, 0x8814

SHADER_DIR = Path(__file__).with_name("shaders")


def _shader(name):
    return (SHADER_DIR / name).read_text(encoding="utf-8")


def _scene_shader(entry):
    """scene.glsl + one entry point, as a complete fragment shader. NOBJ is the object count."""
    header = "#version 330 core\n#define NOBJ %d\n" % len(R.OBJECTS)
    return header + _shader("scene.glsl") + "\n" + _shader(entry)


def _v3(a):
    return QVector3D(float(a[0]), float(a[1]), float(a[2]))


def _luma(c):
    return float(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])


def _functions(ctx):
    """GL entry points for this context. Krita's PyQt5 only ships the 2.1 and 4.1-core wrappers."""
    fmt = ctx.format()
    if (fmt.majorVersion(), fmt.minorVersion()) < (3, 3):
        raise RuntimeError(
            "OpenGL %d.%d context; the shader needs 3.3"
            % (fmt.majorVersion(), fmt.minorVersion())
        )
    core = fmt.profile() == QSurfaceFormat.CoreProfile
    for version, profile in (
        (((4, 1), QSurfaceFormat.CoreProfile),)
        if core
        else (((2, 1), QSurfaceFormat.NoProfile),)
    ):
        vp = QOpenGLVersionProfile()
        vp.setVersion(*version)
        vp.setProfile(profile)
        gl = ctx.versionFunctions(vp)
        if gl is not None and gl.initializeOpenGLFunctions():
            return gl
    raise RuntimeError(
        "no usable OpenGL function table for a %s %d.%d context"
        % ("core" if core else "compatibility", fmt.majorVersion(), fmt.minorVersion())
    )


def _program(vertex, fragment):
    prog = QOpenGLShaderProgram()
    if not (
        prog.addShaderFromSourceCode(QOpenGLShader.Vertex, vertex)
        and prog.addShaderFromSourceCode(QOpenGLShader.Fragment, fragment)
        and prog.link()
    ):
        raise RuntimeError("shader failed: " + prog.log())
    return prog


class GpuScene:
    """Shader programs + state for drawing the scene. Construct and use only while the widget's context
    is current (initializeGL / paintGL); call destroy() before that context goes away.
    """

    def __init__(self, ctx):
        self.gl = _functions(ctx)
        vert = _shader("fullscreen.vert")
        self.prog = _program(vert, _scene_shader("fast.frag"))
        self.vao = QOpenGLVertexArrayObject()
        if not self.vao.create():
            raise RuntimeError("vertex array object unavailable")
        # Global illumination is optional: if it can't compile here the fast renderer still works.
        self.pt_prog = self.show_prog = None
        self.pt_error = None
        try:
            self.pt_prog = _program(vert, _scene_shader("pathtrace.frag"))
            self.show_prog = _program(vert, _shader("show.frag"))
        except RuntimeError as exc:
            self.pt_error = str(exc)
            print("Chroma Sphere: global illumination unavailable (%s)" % exc)
        self.accum, self.samples = None, 0

    def destroy(self):
        self.vao.destroy()
        for prog in (self.prog, self.pt_prog, self.show_prog):
            if prog is not None:
                prog.removeAllShaders()
        self.accum = None

    def clear(self, r, g, b):
        self.gl.glClearColor(r, g, b, 1.0)
        self.gl.glClear(GL_COLOR_BUFFER_BIT)

    # ---- fast renderer
    def draw(self, params, albedo_hex, x, y, w, h):
        """Draw the scene into the viewport (x, y, w, h), in device pixels from the lower-left corner."""
        p = {**R.DEFAULTS, **params}
        self.gl.glViewport(x, y, w, h)
        self.prog.bind()
        self._scene_uniforms(self.prog, p, albedo_hex, x, y, w, h)
        self._fullscreen_triangle()
        self.prog.release()

    # ---- global illumination: progressive path tracing
    def gi_reset(self):
        self.samples = 0

    def gi_step(self, params, albedo_hex, w, h, spp):
        """Add `spp` path-traced samples per pixel to the accumulation buffer (resized/cleared as needed)."""
        gl = self.gl
        if self.accum is None or self.accum.width() != w or self.accum.height() != h:
            fmt = QOpenGLFramebufferObjectFormat()
            fmt.setInternalTextureFormat(
                GL_RGBA32F
            )  # float: sums of hundreds of samples stay exact
            self.accum = QOpenGLFramebufferObject(w, h, fmt)
            self.samples = 0
        self.accum.bind()
        gl.glViewport(0, 0, w, h)
        if self.samples == 0:
            gl.glClearColor(0.0, 0.0, 0.0, 0.0)
            gl.glClear(GL_COLOR_BUFFER_BIT)
        p = {**R.DEFAULTS, **params}
        pr = self.pt_prog
        pr.bind()
        self._scene_uniforms(pr, p, albedo_hex, 0, 0, w, h)
        pr.setUniformValue("frameNo", int(self.samples))
        pr.setUniformValue("spp", int(spp))
        gl.glEnable(GL_BLEND)
        gl.glBlendFunc(GL_ONE, GL_ONE)  # add this pass onto the running sum
        self._fullscreen_triangle()
        gl.glDisable(GL_BLEND)
        pr.release()
        self.accum.release()  # back to the widget's framebuffer
        self.samples += spp

    def gi_show(self, params, x, y, w, h):
        gl, pr = self.gl, self.show_prog
        gl.glViewport(x, y, w, h)
        pr.bind()
        gl.glActiveTexture(GL_TEXTURE0)
        gl.glBindTexture(GL_TEXTURE_2D, self.accum.texture())
        pr.setUniformValue("accum", 0)
        pr.setUniformValue("origin", QVector2D(x, y))
        pr.setUniformValue("expo", float({**R.DEFAULTS, **params}["exposure"]))
        self._fullscreen_triangle()
        gl.glBindTexture(GL_TEXTURE_2D, 0)
        pr.release()

    # ---- shared
    def _fullscreen_triangle(self):
        self.vao.bind()
        self.gl.glDrawArrays(GL_TRIANGLES, 0, 3)
        self.vao.release()

    def _scene_uniforms(self, pr, p, albedo_hex, x, y, w, h):
        fwd, right, up = R._camera()
        lin = R.hex_to_linear
        pr.setUniformValue("res", QVector2D(w, h))
        pr.setUniformValue("origin", QVector2D(x, y))
        pr.setUniformValue(
            "shape", R.SHAPES.index(p["shape"]) if p["shape"] in R.SHAPES else 0
        )
        pr.setUniformValue("yaw", math.radians(R._SHAPE_YAW.get(p["shape"], 0.0)))
        ground_light = np.zeros(3)
        light_ref = 0.0
        for i in range(R.LIGHT_COUNT):
            n = i + 1
            col = (
                lin(p[R.lkey(n, "color")]) * p[R.lkey(n, "power")] * p[R.lkey(n, "on")]
            )
            direction = R.light_dir(p[R.lkey(n, "az")], p[R.lkey(n, "el")])
            ground_light += col * max(direction[1], 0.0) * 0.6
            light_ref += _luma(col)
            pr.setUniformValue("ldir[%d]" % i, _v3(direction))
            pr.setUniformValue("lcol[%d]" % i, _v3(col))
            pr.setUniformValue(
                "lopt[%d]" % i,
                QVector3D(
                    p[R.lkey(n, "shadow")], p[R.lkey(n, "spec")], p[R.lkey(n, "rim")]
                ),
            )
            if i == 0:
                pr.setUniformValue("L", _v3(direction))
                pr.setUniformValue("sunc", _v3(col))
        sky_mid = (lin(p["sky_top"]) + lin(p["sky_horizon"])) * 0.5
        light_ref = max(light_ref + _luma(sky_mid) * p["ambient"], 1e-4)
        for name, vec in (
            ("camPos", R.CAM_POS),
            ("camFwd", fwd),
            ("camRight", right),
            ("camUp", up),
            ("skyTop", lin(p["sky_top"])),
            ("skyHor", lin(p["sky_horizon"])),
            ("gnd", lin(p["ground"])),
            ("groundLight", ground_light),
            ("albedoObj", lin(albedo_hex)),
        ):
            pr.setUniformValue(name, _v3(vec))
        for i, (c, s, _) in enumerate(R.OBJECTS):
            pr.setUniformValue("objs[%d]" % i, QVector4D(c[0], c[1], c[2], s))
        main_center, main_scale, _ = R.OBJECTS[0]
        fog_start = float(
            np.linalg.norm(R.CAM_POS - np.array(main_center)) + main_scale
        )
        for name, val in (
            ("tanHalf", R.TAN_HALF_FOV),
            ("ambient", p["ambient"]),
            ("wrapv", p["wrap"]),
            ("sssv", p["sss"]),
            ("specv", p["specular"]),
            ("rough", p["roughness"]),
            ("expo", p["exposure"]),
            ("fog", p["fog"]),
            ("reflectv", p["reflect"]),
            ("toon", p["toon"]),
            ("flatView", p["flat"]),
            ("aoStrength", p["ao"]),
            ("fogStart", fog_start),
            ("lightRef", light_ref),
        ):
            pr.setUniformValue(name, float(val))  # bool/int params coerce to 0.0/1.0
        pr.setUniformValue("aaGrid", 2 if p["aa"] else 1)
        pr.setUniformValue("toonBands", int(round(min(max(p["toon_bands"], 2), 6))))
