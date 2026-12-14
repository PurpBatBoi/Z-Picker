"""Draws the scene (scene.py) with the GLSL shaders in shaders/. `GpuScene` draws with the current
context of the preview's QOpenGLWidget, so Qt owns all context switching (Krita's canvas is a
QOpenGLWidget too). Creating it raises if the context can't run the shaders; the docker then shows
the error instead of the preview."""

import ast
import math
import struct
import zipfile
from pathlib import Path

from PyQt5.QtGui import (
    QOpenGLFramebufferObject,
    QOpenGLFramebufferObjectFormat,
    QOpenGLPixelTransferOptions,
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
from . import scene as S

try:
    from PyQt5 import sip
except ImportError:  # older PyQt5 builds ship sip as a top-level module
    import sip

GL_COLOR_BUFFER_BIT, GL_TRIANGLES, GL_BLEND, GL_ONE = 0x4000, 0x0004, 0x0BE2, 1
GL_TEXTURE_2D, GL_TEXTURE0, GL_RGBA32F, GL_RGBA16F = 0x0DE1, 0x84C0, 0x8814, 0x881A
GL_TEXTURE_MAG_FILTER, GL_TEXTURE_MIN_FILTER, GL_LINEAR = 0x2800, 0x2801, 0x2601
GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T, GL_REPEAT, GL_CLAMP_TO_EDGE = (
    0x2802,
    0x2803,
    0x2901,
    0x812F,
)

SHADER_DIR = Path(__file__).with_name("shaders")
MESH_DIR = Path(__file__).with_name("meshes")
MESH_SHAPE_INDEX = (
    6  # the shader's shape number for every mesh shape (the bound grid differs)
)
# texture units: 0 = GI accumulation, 1 = mesh grid, 2 = HDRI, 3 = denoiser guide (G-buffer),
# 4 = mesh face normals, 5 = blurred HDRI
ACCUM_UNIT, MESH_UNIT, HDRI_UNIT, GBUF_UNIT, NORMAL_UNIT, BLUR_UNIT = 0, 1, 2, 3, 4, 5
HDRI_WIDTH = 1024  # HDRIs are shrunk to this width: environment lighting needs no more
HDRI_BLUR = (
    128  # texel size of the blurred HDRI copy used for ambient light (8 x 4 texels)
)


def _shader(name):
    return (SHADER_DIR / name).read_text(encoding="utf-8")


def _fragment(*parts):
    """A complete fragment shader: version and NOBJ (the object count), color.glsl, then `parts`."""
    header = "#version 330 core\n#define NOBJ %d\n" % len(S.OBJECTS)
    return header + "\n".join(_shader(name) for name in ("color.glsl",) + parts)


def _npz_array(path, name, descr):
    """(shape, bytearray) of array `name` in an .npz archive, read without numpy. `descr` is the
    dtype the array must have, in numpy's notation (e.g. "<f2" = little-endian float16).
    """
    with zipfile.ZipFile(path) as archive, archive.open(name + ".npy") as f:
        if f.read(6) != b"\x93NUMPY":
            raise ValueError("%s: not a .npy array" % name)
        # header length field: v1 2 bytes, v2+ 4
        size_fmt = "<H" if f.read(2)[0] == 1 else "<I"
        (header_len,) = struct.unpack(size_fmt, f.read(struct.calcsize(size_fmt)))
        header = ast.literal_eval(f.read(header_len).decode("latin1"))
        if header["descr"] != descr or header["fortran_order"]:
            raise ValueError("%s: unexpected layout %r" % (name, header))
        data = bytearray(math.prod(header["shape"]) * int(descr[2:]))
        if f.readinto(data) != len(data):
            raise ValueError("%s: truncated" % name)
    return header["shape"], data


def _texture3d(shape, fmt, source_format, source_type, data):
    """Linear-filtered 3D texture from `data` laid out [z, y, x(, channels)] as `shape`."""
    tex = QOpenGLTexture(QOpenGLTexture.Target3D)
    tex.setSize(shape[2], shape[1], shape[0])
    tex.setFormat(fmt)
    tex.allocateStorage(source_format, source_type)
    options = QOpenGLPixelTransferOptions()
    options.setAlignment(1)  # rows are tightly packed whatever the grid size
    tex.setData(source_format, source_type, sip.voidptr(data), options)
    tex.setMinMagFilters(QOpenGLTexture.Linear, QOpenGLTexture.Linear)
    tex.setWrapMode(QOpenGLTexture.ClampToEdge)
    return tex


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
        self.hdri_prog = None  # prepares HDRIs, compiled when the first one is loaded
        self.hdri = None  # (path, (image, blurred) framebuffers or None if unusable)
        # shape name -> (QOpenGLTexture, half extent), or None if it failed to load
        self.meshes = {}
        # shape name -> 3D texture, None if missing; only while Flat faces is on
        self.face_normals = {}

    def destroy(self):
        self.vao.destroy()
        for prog in (
            self.prog,
            self.pt_prog,
            self.show_prog,
            self.gbuf_prog,
            self.hdri_prog,
        ):
            if prog is not None:
                prog.removeAllShaders()
        self.accum = self.gbuf = self.hdri = None  # framebuffers free their GL objects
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
        p = {**S.DEFAULTS, **params}
        self._hdri(p["hdri"])  # before binding: preparing an HDRI draws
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
        p = {**S.DEFAULTS, **params}
        self._hdri(p["hdri"])  # before binding: preparing an HDRI draws
        if self.accum is None or self.accum.width() != w or self.accum.height() != h:
            fmt = QOpenGLFramebufferObjectFormat()
            # float: sums of hundreds of samples stay exact
            fmt.setInternalTextureFormat(GL_RGBA32F)
            self.accum = QOpenGLFramebufferObject(w, h, fmt)
            self.gbuf = QOpenGLFramebufferObject(w, h, fmt)
            self.samples = 0
        # new scene: guide image for the denoiser, then an empty sum
        if self.samples == 0:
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
        for i in range(S.LIGHT_COUNT):
            size = math.radians(p[S.lkey(i + 1, "size")])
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
        p = {**S.DEFAULTS, **params}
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
                path = MESH_DIR / S.MESH_SHAPES[shape]
                size, grid = _npz_array(path, "sdf", "<f2")
                (half,) = struct.unpack("<f", _npz_array(path, "half", "<f4")[1])
                tex = _texture3d(
                    size,
                    QOpenGLTexture.R16F,
                    QOpenGLTexture.Red,
                    QOpenGLTexture.Float16,
                    grid,
                )
                self.meshes[shape] = (tex, half)
            except Exception as exc:  # missing/broken file: draw a sphere instead
                print(
                    "Z-Picker: mesh shape %r unavailable (%s), showing a sphere"
                    % (shape, exc)
                )
                self.meshes[shape] = None
        return self.meshes[shape]

    def _face_normals(self, shape):
        """3D texture of a mesh shape's nearest-face normals (flat shading), loaded on first use."""
        if shape not in self.face_normals:
            try:
                size, grid = _npz_array(
                    MESH_DIR / S.MESH_SHAPES[shape], "normals", "|i1"
                )
                self.face_normals[shape] = _texture3d(
                    size,
                    QOpenGLTexture.RGB8_SNorm,
                    QOpenGLTexture.RGB,
                    QOpenGLTexture.Int8,
                    grid,
                )
            # e.g. baked before normals were stored: smooth shading
            except Exception as exc:
                print("Z-Picker: flat faces unavailable for %r (%s)" % (shape, exc))
                self.face_normals[shape] = None
        return self.face_normals[shape]

    def _hdri(self, path):
        """(image, blurred) framebuffers holding an HDRI file, prepared when the path changes; None
        if there is none or it is unusable. Call before binding a program: preparing draws.
        """
        if self.hdri is None or self.hdri[0] != path:
            self.hdri = (path, None)  # a failed file is not retried every frame
            if path:
                try:
                    self.hdri = (path, self._prepare_hdri(path))
                except Exception as exc:  # unreadable file: keep the gradient sky
                    print(
                        "Z-Picker: HDRI %r unavailable (%s), using the sky colours"
                        % (path, exc)
                    )
        return self.hdri[1]

    def _prepare_hdri(self, path):
        """Upload the file's raw RGBE bytes, then decode and shrink them on the GPU (hdri.frag) into
        an image at most HDRI_WIDTH wide, and blur that into a tiny copy for ambient light.
        """
        w, h, rgbe = hdr.load_rgbe(path)
        src = QOpenGLTexture(QOpenGLTexture.Target2D)
        src.setSize(w, h)
        src.setFormat(QOpenGLTexture.RGBA8_UNorm)
        src.allocateStorage(QOpenGLTexture.RGBA, QOpenGLTexture.UInt8)
        src.setData(QOpenGLTexture.RGBA, QOpenGLTexture.UInt8, sip.voidptr(rgbe))
        del rgbe
        try:
            step = -(-w // HDRI_WIDTH)
            image = self._hdri_pass(
                src.textureId(), w // step, h // step, step, step, True
            )
        finally:
            src.destroy()
        bw = max(1, image.width() // HDRI_BLUR)
        bh = max(1, image.height() // HDRI_BLUR)
        blurred = self._hdri_pass(
            image.texture(), bw, bh, image.width() // bw, image.height() // bh, False
        )
        return image, blurred

    def _hdri_pass(self, src, w, h, step_x, step_y, rgbe):
        """A w x h half-float framebuffer whose texels average step_x x step_y blocks of texture
        `src` (decoding RGBE bytes if `rgbe`), filtered and wrapped for equirectangular lookups.
        """
        gl = self.gl
        if self.hdri_prog is None:
            self.hdri_prog = _program(
                _shader("fullscreen.vert"), "#version 330 core\n" + _shader("hdri.frag")
            )
        fmt = QOpenGLFramebufferObjectFormat()
        fmt.setInternalTextureFormat(GL_RGBA16F)
        fbo = QOpenGLFramebufferObject(w, h, fmt)
        fbo.bind()
        gl.glViewport(0, 0, w, h)
        pr = self.hdri_prog
        pr.bind()
        gl.glActiveTexture(GL_TEXTURE0 + HDRI_UNIT)
        gl.glBindTexture(GL_TEXTURE_2D, src)
        pr.setUniformValue("src", HDRI_UNIT)
        pr.setUniformValue("stepX", int(step_x))
        pr.setUniformValue("stepY", int(step_y))
        pr.setUniformValue("rgbe", 1 if rgbe else 0)
        self._fullscreen_triangle()
        pr.release()
        fbo.release()  # back to the widget's framebuffer
        gl.glBindTexture(GL_TEXTURE_2D, fbo.texture())
        for name, value in (
            (GL_TEXTURE_MIN_FILTER, GL_LINEAR),
            (GL_TEXTURE_MAG_FILTER, GL_LINEAR),
            (GL_TEXTURE_WRAP_S, GL_REPEAT),  # around the horizon
            (GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE),
        ):
            gl.glTexParameteri(GL_TEXTURE_2D, name, value)
        gl.glBindTexture(GL_TEXTURE_2D, 0)
        gl.glActiveTexture(GL_TEXTURE0)  # Qt's default unit
        return fbo

    def _env_uniforms(self, pr, p):
        # Samplers always get their own units, used or not: samplers of different types left on the
        # same unit (all default to 0) make every draw fail (GL_INVALID_OPERATION).
        pr.setUniformValue("meshSdf", MESH_UNIT)
        pr.setUniformValue("hdri", HDRI_UNIT)
        pr.setUniformValue("hdriBlur", BLUR_UNIT)
        pr.setUniformValue("meshNormals", NORMAL_UNIT)
        env = self._hdri(p["hdri"])  # already prepared by draw / gi_step
        pr.setUniformValue("hdriOn", 0 if env is None else 1)
        if env is not None:
            for unit, fbo in zip((HDRI_UNIT, BLUR_UNIT), env):
                self.gl.glActiveTexture(GL_TEXTURE0 + unit)
                self.gl.glBindTexture(GL_TEXTURE_2D, fbo.texture())
            self.gl.glActiveTexture(GL_TEXTURE0)
        pr.setUniformValue("hdriStrength", float(p["hdri_strength"]))
        pr.setUniformValue("hdriRot", float(p["hdri_rotation"]) / 360.0)

    def _shape_uniforms(self, pr, p):
        shape = p["shape"] if p["shape"] in S.SHAPES else "sphere"
        index, eps = S.SHAPES.index(shape), 1e-3
        flat = 1 if p["faceted"] and shape not in S.MESH_SHAPES else 0  # meshes: below
        if shape in S.MESH_SHAPES:
            mesh = self._mesh(shape)
            if mesh is None:
                index = 0
            else:
                tex, half = mesh
                tex.bind(MESH_UNIT, QOpenGLTexture.ResetTextureUnit)
                pr.setUniformValue("meshHalf", half)
                index = MESH_SHAPE_INDEX
                # half a grid cell: smooth normals across cells
                eps = half / tex.width()
                faces = self._face_normals(shape) if p["faceted"] else None
                if faces is not None:
                    faces.bind(NORMAL_UNIT, QOpenGLTexture.ResetTextureUnit)
                    flat = 1
        pr.setUniformValue("flatFaces", flat)
        pr.setUniformValue("facets", float(max(4, 4 * round(p["facets"] / 4))))
        pr.setUniformValue("shape", index)
        pr.setUniformValue("normalEps", eps)
        pr.setUniformValue("yaw", math.radians(S.shape_yaw(p)))

    def _tone_uniforms(self, pr, p):
        pr.setUniformValue("expo", float(p["exposure"]))
        tone = S.TONEMAPS.index(p["tonemap"]) if p["tonemap"] in S.TONEMAPS else 0
        pr.setUniformValue("toneMode", tone)

    def _scene_uniforms(self, pr, p, albedo_hex, x, y, w, h):
        fwd, right, up = S.camera()
        lin = S.hex_to_linear
        pr.setUniformValue("res", QVector2D(w, h))
        pr.setUniformValue("origin", QVector2D(x, y))
        self._shape_uniforms(pr, p)
        self._env_uniforms(pr, p)
        ground_light = [0.0, 0.0, 0.0]
        light_ref = 0.0
        for i in range(S.LIGHT_COUNT):
            n = i + 1
            power = p[S.lkey(n, "power")] * p[S.lkey(n, "on")]
            col = [c * power for c in lin(p[S.lkey(n, "color")])]
            direction = S.light_dir(p[S.lkey(n, "az")], p[S.lkey(n, "el")])
            for k in range(3):
                ground_light[k] += col[k] * max(direction[1], 0.0) * 0.6
            light_ref += _luma(col)
            pr.setUniformValue("ldir[%d]" % i, _v3(direction))
            pr.setUniformValue("lcol[%d]" % i, _v3(col))
            pr.setUniformValue(
                "lopt[%d]" % i,
                QVector3D(
                    p[S.lkey(n, "shadow")], p[S.lkey(n, "spec")], p[S.lkey(n, "rim")]
                ),
            )
            if i == 0:
                pr.setUniformValue("L", _v3(direction))
                pr.setUniformValue("sunc", _v3(col))
        sky_mid = [
            (a + b) * 0.5 for a, b in zip(lin(p["sky_top"]), lin(p["sky_horizon"]))
        ]
        light_ref = max(light_ref + _luma(sky_mid) * p["ambient"], 1e-4)
        for name, vec in (
            ("camPos", S.CAM_POS),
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
        for i, (c, s, _) in enumerate(S.OBJECTS):
            pr.setUniformValue("objs[%d]" % i, QVector4D(c[0], c[1], c[2], s))
        for name, val in (
            ("tanHalf", S.TAN_HALF_FOV),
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
            ("fogStart", S.fog_start()),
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
