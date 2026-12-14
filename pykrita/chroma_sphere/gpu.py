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
    QOpenGLTexture,
    QOpenGLVersionProfile,
    QOpenGLVertexArrayObject,
    QSurfaceFormat,
    QVector2D,
    QVector3D,
    QVector4D,
)

from . import hdr
from . import renderer as R

try:
    from PyQt5 import sip
except ImportError:  # older PyQt5 builds ship sip as a top-level module
    import sip

GL_COLOR_BUFFER_BIT, GL_TRIANGLES, GL_BLEND, GL_ONE = 0x4000, 0x0004, 0x0BE2, 1
GL_TEXTURE_2D, GL_TEXTURE0, GL_RGBA32F = 0x0DE1, 0x84C0, 0x8814

SHADER_DIR = Path(__file__).with_name("shaders")
MESH_DIR = Path(__file__).with_name("meshes")
MESH_SHAPE_INDEX = (
    6  # the shader's shape number for every mesh shape (the bound grid differs)
)
# texture units: 0 = GI accumulation, 1 = mesh grid, 2 = HDRI, 3 = denoiser guide (G-buffer),
# 4 = mesh face normals
ACCUM_UNIT, MESH_UNIT, HDRI_UNIT, GBUF_UNIT, NORMAL_UNIT = 0, 1, 2, 3, 4
HALF_MAX = 60000.0  # HDRI values are clamped below the half-float maximum (65504): a sun can exceed it


def _shader(name):
    return (SHADER_DIR / name).read_text(encoding="utf-8")


def _fragment(*parts):
    """A complete fragment shader: version and NOBJ (the object count), color.glsl, then `parts`."""
    header = "#version 330 core\n#define NOBJ %d\n" % len(R.OBJECTS)
    return header + "\n".join(_shader(name) for name in ("color.glsl",) + parts)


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
        self.prog = _program(vert, _fragment("scene.glsl", "fast.frag"))
        self.vao = QOpenGLVertexArrayObject()
        if not self.vao.create():
            raise RuntimeError("vertex array object unavailable")
        # Global illumination is optional: if it can't compile here the fast renderer still works.
        self.pt_prog = self.show_prog = self.gbuf_prog = None
        self.pt_error = None
        try:
            self.pt_prog = _program(vert, _fragment("scene.glsl", "pathtrace.frag"))
            self.gbuf_prog = _program(vert, _fragment("scene.glsl", "gbuffer.frag"))
            self.show_prog = _program(vert, _fragment("show.frag"))
        except RuntimeError as exc:
            self.pt_error = str(exc)
            print("Z-Picker: global illumination unavailable (%s)" % exc)
        self.accum, self.gbuf, self.samples = None, None, 0
        self.hdri = None  # (path, texture or None if it failed, blur mip level)
        self.meshes = (
            {}
        )  # shape name -> (QOpenGLTexture, half extent), or None if it failed to load
        self.face_normals = (
            {}
        )  # shape name -> 3D texture, None if missing; only while Flat faces is on

    def destroy(self):
        self.vao.destroy()
        for prog in (self.prog, self.pt_prog, self.show_prog, self.gbuf_prog):
            if prog is not None:
                prog.removeAllShaders()
        self.accum = self.gbuf = None
        if self.hdri is not None and self.hdri[1] is not None:
            self.hdri[1].destroy()
        self.hdri = None
        for entry in self.meshes.values():
            if entry is not None:
                entry[0].destroy()
        for tex in self.face_normals.values():
            if tex is not None:
                tex.destroy()
        self.meshes, self.face_normals = {}, {}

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

    def gi_fit(self, w, h):
        """Restart the accumulation if the preview's pixel size changed (e.g. docker docked/resized):
        the buffer holds one sum per pixel, so an old-size buffer would show black past its edge.
        """
        if self.accum is not None and (self.accum.width(), self.accum.height()) != (
            w,
            h,
        ):
            self.accum, self.gbuf, self.samples = None, None, 0

    def gi_step(self, params, albedo_hex, w, h, spp):
        """Add `spp` path-traced samples per pixel to the accumulation buffer (resized/cleared as needed)."""
        gl = self.gl
        if self.accum is None or self.accum.width() != w or self.accum.height() != h:
            fmt = QOpenGLFramebufferObjectFormat()
            fmt.setInternalTextureFormat(
                GL_RGBA32F
            )  # float: sums of hundreds of samples stay exact
            self.accum = QOpenGLFramebufferObject(w, h, fmt)
            self.gbuf = QOpenGLFramebufferObject(w, h, fmt)
            self.samples = 0
        p = {**R.DEFAULTS, **params}
        if (
            self.samples == 0
        ):  # new scene: guide image for the denoiser, then an empty sum
            self.gbuf.bind()
            gl.glViewport(0, 0, w, h)
            self.gbuf_prog.bind()
            self._scene_uniforms(self.gbuf_prog, p, albedo_hex, 0, 0, w, h)
            self._fullscreen_triangle()
            self.gbuf_prog.release()
            self.accum.bind()
            gl.glClearColor(0.0, 0.0, 0.0, 0.0)
            gl.glClear(GL_COLOR_BUFFER_BIT)
        self.accum.bind()
        gl.glViewport(0, 0, w, h)
        pr = self.pt_prog
        pr.bind()
        self._scene_uniforms(pr, p, albedo_hex, 0, 0, w, h)
        pr.setUniformValue("frameNo", int(self.samples))
        pr.setUniformValue("spp", int(spp))
        pr.setUniformValue("bounces", int(round(p["gi_bounces"])))
        pr.setUniformValue("fireClamp", float(p["gi_clamp"]))
        pr.setUniformValue("aperture", float(p["dof_aperture"]))
        pr.setUniformValue("focusDist", float(p["dof_focus"]))
        for i in range(R.LIGHT_COUNT):
            size = math.radians(p[R.lkey(i + 1, "size")])
            pr.setUniformValue("lsize[%d]" % i, math.tan(size))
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
        p = {**R.DEFAULTS, **params}
        for unit, fbo, name in (
            (GBUF_UNIT, self.gbuf, "gbuf"),
            (ACCUM_UNIT, self.accum, "accum"),
        ):
            gl.glActiveTexture(GL_TEXTURE0 + unit)
            gl.glBindTexture(GL_TEXTURE_2D, fbo.texture())
            pr.setUniformValue(name, unit)
        pr.setUniformValue("origin", QVector2D(x, y))
        pr.setUniformValue("denoise", float(p["gi_denoise"]))
        self._tone_uniforms(pr, p)
        self._fullscreen_triangle()
        for unit in (GBUF_UNIT, ACCUM_UNIT):  # unbind, ending on unit 0 (Qt's default)
            gl.glActiveTexture(GL_TEXTURE0 + unit)
            gl.glBindTexture(GL_TEXTURE_2D, 0)
        pr.release()

    # ---- shared
    def _fullscreen_triangle(self):
        self.vao.bind()
        self.gl.glDrawArrays(GL_TRIANGLES, 0, 3)
        self.vao.release()

    def _mesh(self, shape):
        """(3D texture, half extent) of a mesh shape's distance grid, loaded on first use."""
        if shape not in self.meshes:
            try:
                with np.load(MESH_DIR / R.MESH_SHAPES[shape]) as data:
                    grid = np.ascontiguousarray(
                        data["sdf"], dtype=np.float32
                    )  # [z, y, x]
                    half = float(data["half"])
                tex = QOpenGLTexture(QOpenGLTexture.Target3D)
                tex.setSize(grid.shape[2], grid.shape[1], grid.shape[0])
                tex.setFormat(QOpenGLTexture.R16F)
                tex.allocateStorage(QOpenGLTexture.Red, QOpenGLTexture.Float32)
                tex.setData(
                    QOpenGLTexture.Red,
                    QOpenGLTexture.Float32,
                    sip.voidptr(grid.ctypes.data),
                )
                tex.setMinMagFilters(QOpenGLTexture.Linear, QOpenGLTexture.Linear)
                tex.setWrapMode(QOpenGLTexture.ClampToEdge)
                self.meshes[shape] = (tex, half)
            except Exception as exc:  # missing/broken file: draw a sphere instead
                print(
                    "Z-Picker: mesh shape %r unavailable (%s), showing a sphere"
                    % (shape, exc)
                )
                self.meshes[shape] = None
        return self.meshes[shape]

    def _hdri(self, path):
        """(texture, blur mip level) of an HDRI file, loaded when the path changes; None if unusable."""
        if self.hdri is None or self.hdri[0] != path:
            if self.hdri is not None and self.hdri[1] is not None:
                self.hdri[1].destroy()
            tex, lod = None, 0.0
            try:
                img = np.ascontiguousarray(np.minimum(hdr.load_hdr(path), HALF_MAX))
                tex = QOpenGLTexture(QOpenGLTexture.Target2D)
                tex.setSize(img.shape[1], img.shape[0])
                tex.setFormat(QOpenGLTexture.RGB16F)
                tex.setMipLevels(
                    tex.maximumMipLevels()
                )  # filled by setData (auto mipmaps)
                tex.allocateStorage(QOpenGLTexture.RGB, QOpenGLTexture.Float32)
                tex.setData(
                    QOpenGLTexture.RGB,
                    QOpenGLTexture.Float32,
                    sip.voidptr(img.ctypes.data),
                )
                tex.setMinMagFilters(
                    QOpenGLTexture.LinearMipMapLinear, QOpenGLTexture.Linear
                )
                tex.setWrapMode(QOpenGLTexture.DirectionS, QOpenGLTexture.Repeat)
                tex.setWrapMode(QOpenGLTexture.DirectionT, QOpenGLTexture.ClampToEdge)
                lod = max(
                    tex.mipLevels() - 4.0, 0.0
                )  # ~16 x 8 texels: soft light for ambient
            except Exception as exc:  # unreadable file: keep the gradient sky
                print(
                    "Z-Picker: HDRI %r unavailable (%s), using the sky colours"
                    % (path, exc)
                )
                tex = None
            self.hdri = (path, tex, lod)
        return None if self.hdri[1] is None else self.hdri[1:]

    def _env_uniforms(self, pr, p):
        # Samplers always get their own units, used or not: samplers of different types left on the
        # same unit (all default to 0) make every draw fail (GL_INVALID_OPERATION).
        pr.setUniformValue("meshSdf", MESH_UNIT)
        pr.setUniformValue("hdri", HDRI_UNIT)
        pr.setUniformValue("meshNormals", NORMAL_UNIT)
        env = self._hdri(p["hdri"]) if p["hdri"] else None
        pr.setUniformValue("hdriOn", 0 if env is None else 1)
        if env is not None:
            tex, lod = env
            tex.bind(HDRI_UNIT, QOpenGLTexture.ResetTextureUnit)
            pr.setUniformValue("hdriLod", float(lod))
        pr.setUniformValue("hdriStrength", float(p["hdri_strength"]))
        pr.setUniformValue("hdriRot", float(p["hdri_rotation"]) / 360.0)

    def _face_normals(self, shape):
        """3D texture of a mesh shape's nearest-face normals (flat shading), loaded on first use."""
        if shape not in self.face_normals:
            try:
                with np.load(MESH_DIR / R.MESH_SHAPES[shape]) as data:
                    grid = np.ascontiguousarray(
                        data["normals"], dtype=np.int8
                    )  # [z, y, x, 3]
                tex = QOpenGLTexture(QOpenGLTexture.Target3D)
                tex.setSize(grid.shape[2], grid.shape[1], grid.shape[0])
                tex.setFormat(QOpenGLTexture.RGB8_SNorm)
                tex.allocateStorage(QOpenGLTexture.RGB, QOpenGLTexture.Int8)
                tex.setData(
                    QOpenGLTexture.RGB,
                    QOpenGLTexture.Int8,
                    sip.voidptr(grid.ctypes.data),
                )
                tex.setMinMagFilters(QOpenGLTexture.Linear, QOpenGLTexture.Linear)
                tex.setWrapMode(QOpenGLTexture.ClampToEdge)
                self.face_normals[shape] = tex
            except (
                Exception
            ) as exc:  # e.g. baked before normals were stored: keep smooth shading
                print("Z-Picker: flat faces unavailable for %r (%s)" % (shape, exc))
                self.face_normals[shape] = None
        return self.face_normals[shape]

    def _shape_uniforms(self, pr, p):
        shape = p["shape"] if p["shape"] in R.SHAPES else "sphere"
        index, eps = R.SHAPES.index(shape), 1e-3
        flat = 1 if p["faceted"] and shape not in R.MESH_SHAPES else 0  # meshes: below
        if shape in R.MESH_SHAPES:
            mesh = self._mesh(shape)
            if mesh is None:
                index = 0
            else:
                tex, half = mesh
                tex.bind(MESH_UNIT, QOpenGLTexture.ResetTextureUnit)
                pr.setUniformValue("meshHalf", half)
                index = MESH_SHAPE_INDEX
                eps = (
                    half / tex.width()
                )  # half a grid cell: smooth normals across cells
                faces = self._face_normals(shape) if p["faceted"] else None
                if faces is not None:
                    faces.bind(NORMAL_UNIT, QOpenGLTexture.ResetTextureUnit)
                    flat = 1
        pr.setUniformValue("flatFaces", flat)
        pr.setUniformValue("facets", float(max(4, 4 * round(p["facets"] / 4))))
        pr.setUniformValue("shape", index)
        pr.setUniformValue("normalEps", eps)
        pr.setUniformValue("yaw", math.radians(R.shape_yaw(p)))

    def _tone_uniforms(self, pr, p):
        pr.setUniformValue("expo", float(p["exposure"]))
        tone = R.TONEMAPS.index(p["tonemap"]) if p["tonemap"] in R.TONEMAPS else 0
        pr.setUniformValue("toneMode", tone)

    def _scene_uniforms(self, pr, p, albedo_hex, x, y, w, h):
        fwd, right, up = R._camera()
        lin = R.hex_to_linear
        pr.setUniformValue("res", QVector2D(w, h))
        pr.setUniformValue("origin", QVector2D(x, y))
        self._shape_uniforms(pr, p)
        self._env_uniforms(pr, p)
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
            ("sssRadius", p["sss_radius"]),
            ("specv", p["specular"]),
            ("rough", p["roughness"]),
            ("fog", p["fog"]),
            ("reflectv", p["reflect"]),
            ("toon", p["toon"]),
            ("flatView", p["flat"]),
            ("aoStrength", p["ao"]),
            ("fogStart", fog_start),
            ("lightRef", light_ref),
            ("emitv", p["emission"]),
            ("metal", p["metallic"]),
            ("glass", p["glass"]),
            ("ior", p["ior"]),
            ("glassDensity", p["glass_density"]),
            ("groundReflect", p["ground_reflect"]),
            ("groundRough", p["ground_rough"]),
        ):
            pr.setUniformValue(name, float(val))  # bool/int params coerce to 0.0/1.0
        self._tone_uniforms(pr, p)
        pr.setUniformValue("aaGrid", 2 if p["aa"] else 1)
        pr.setUniformValue("toonBands", int(round(min(max(p["toon_bands"], 2), 6))))
