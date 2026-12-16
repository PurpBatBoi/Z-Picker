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
# texture units: 0 = GI accumulation, 1 = mesh triangles, 2 = HDRI, 3 = denoiser guide (G-buffer),
# 4 = mesh normals, 5 = blurred HDRI, 6 = mesh BVH nodes
ACCUM_UNIT, TRI_UNIT, HDRI_UNIT, GBUF_UNIT, NORMAL_UNIT, BLUR_UNIT, NODE_UNIT = range(7)
# Texels per row of the mesh data textures. OpenGL 3.3 guarantees textures 1024 texels wide and
# high: up to 349,525 triangles.
TEX_W = 1024
HDRI_WIDTH = 1024  # HDRIs are shrunk to this width: environment lighting needs no more
HDRI_BLUR = (
    128  # texel size of the blurred HDRI copy used for ambient light (8 x 4 texels)
)


def _shader(name):
    return (SHADER_DIR / name).read_text(encoding="utf-8")


# Shader features compiled in only when the material uses them (see scene.glsl): a shader without
# them needs fewer registers, so more pixels run at once.
FEATURES = ("TRACED", "COAT", "SHEEN", "FILM", "SSS", "TOON", "WALK")
# Below this roughness the fast renderer traces the shapes' reflections; rougher ones reflect the sky.
TRACE_ROUGHNESS = 0.3


def _fragment(parts, features=()):
    """A complete fragment shader: version, NOBJ (the object count), TEX_W and each of FEATURES as 1
    if in `features` else 0, color.glsl, then the shader files `parts`.
    """
    header = "#version 330 core\n#define NOBJ %d\n#define TEX_W %d\n" % (
        len(S.OBJECTS),
        TEX_W,
    )
    header += "".join("#define %s %d\n" % (f, f in features) for f in FEATURES)
    return header + "\n".join(_shader(name) for name in ("color.glsl",) + parts)


def _traced(p):
    """(shapes, ground): whether the fast renderer traces the base layer's reflections of each."""
    shapes = (
        p["metallic"] > 0
        or p["glass"] > 0
        or (p["roughness"] < TRACE_ROUGHNESS and p["specular"] > 0)
    )
    return shapes, bool(p["ground_on"] and p["ground_reflect"] > 0)


def _features(p, fast):
    """The FEATURES params p needs: for the fast renderer, or else the path tracer."""
    on = {
        "COAT": p["coat"] > 0,
        "SHEEN": p["sheen"] > 0,
        "FILM": p["film"] > 0,
        "SSS": p["sss"] > 0,
        "WALK": (p["glass"] > 0 and p["metallic"] < 1) or p["alpha"] < 1,
    }
    if fast:
        on["TOON"] = p["toon"] > 0
        on["TRACED"] = any(_traced(p)) or on["COAT"] or on["WALK"]
    return tuple(f for f in FEATURES if on.get(f))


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


def _texel_texture(path, name):
    """RGBA float texture holding array `name` of a mesh .npz, one row of the array per texel, TEX_W
    texels per texture row (the shaders read it with texelFetch)."""
    shape, data = _npz_array(path, name, "<f4")
    if len(shape) != 2 or shape[1] != 4:
        raise ValueError("%s: expected rows of 4 floats, got %r" % (name, shape))
    rows = -(-shape[0] // TEX_W)
    data += bytes((rows * TEX_W - shape[0]) * 16)  # fill the last row
    tex = QOpenGLTexture(QOpenGLTexture.Target2D)
    tex.setSize(TEX_W, rows)
    tex.setFormat(QOpenGLTexture.RGBA32F)
    tex.allocateStorage(QOpenGLTexture.RGBA, QOpenGLTexture.Float32)
    tex.setData(QOpenGLTexture.RGBA, QOpenGLTexture.Float32, sip.voidptr(data))
    tex.setMinMagFilters(QOpenGLTexture.Nearest, QOpenGLTexture.Nearest)
    return tex


def _v3(a):
    return QVector3D(float(a[0]), float(a[1]), float(a[2]))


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
        # (entry point, features) -> program: compiled on first use, one per feature set
        self.programs = {}
        self._program("fast.frag", ())  # raises here if the shaders can't run at all
        self.vao = QOpenGLVertexArrayObject()
        if not self.vao.create():
            raise RuntimeError("vertex array object unavailable")
        # Global illumination is optional: if it can't compile here the fast renderer still works.
        # pt_prog: the plain path tracer, None if unavailable (gi_step uses the material's variant).
        vert = _shader("fullscreen.vert")
        self.pt_prog = self.show_prog = self.gbuf_prog = None
        self.pt_error = None
        try:
            self.pt_prog = self._program("pathtrace.frag", ())
            self.gbuf_prog = self._program("gbuffer.frag", ())
            self.show_prog = _program(vert, _fragment(("show.frag",)))
        except RuntimeError as exc:
            self.pt_error = str(exc)
            print("Z-Picker: global illumination unavailable (%s)" % exc)
        self.accum, self.gbuf, self.samples = None, None, 0
        self.hdri_prog = None  # prepares HDRIs, compiled when the first one is loaded
        self.hdri = None  # (path, (image, blurred) framebuffers or None if unusable)
        # shape name -> ((triangles, normals, BVH nodes) textures, simplified copy's root node),
        # loaded on first use
        self.meshes = {}

    def destroy(self):
        self.vao.destroy()
        for prog in (*self.programs.values(), self.show_prog, self.hdri_prog):
            if prog is not None:
                prog.removeAllShaders()
        self.programs = {}
        self.accum = self.gbuf = self.hdri = None  # framebuffers free their GL objects
        for textures, _root in self.meshes.values():
            for tex in textures:
                tex.destroy()
        self.meshes = {}

    def clear(self, r, g, b):
        self.gl.glClearColor(r, g, b, 1.0)
        self.gl.glClear(GL_COLOR_BUFFER_BIT)

    # ---- fast renderer
    def draw(self, params, albedo_hex, x, y, w, h):
        """Draw the scene into the viewport (x, y, w, h), in device pixels from the lower-left corner."""
        p = {**S.DEFAULTS, **params}
        self._hdri(p["hdri"])  # before binding: preparing an HDRI draws
        self.gl.glViewport(x, y, w, h)
        pr = self._program("fast.frag", _features(p, True))
        pr.bind()
        self._scene_uniforms(pr, p, albedo_hex, x, y, w, h)
        self._fullscreen_triangle()
        pr.release()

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
        pr = self._program("pathtrace.frag", _features(p, False))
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
    def _program(self, entry, features):
        """The scene shader with entry point `entry` (a .frag file) and `features`, compiled on
        first use. Raises if it doesn't compile."""
        key = (entry, features)
        if key not in self.programs:
            frag = _fragment(("scene.glsl", entry), features)
            self.programs[key] = _program(_shader("fullscreen.vert"), frag)
        return self.programs[key]

    def _fullscreen_triangle(self):
        self.vao.bind()
        self.gl.glDrawArrays(GL_TRIANGLES, 0, 3)
        self.vao.release()

    def _mesh(self, shape):
        """((triangles, normals, BVH nodes) textures, root node of the simplified copy) of a shape's
        mesh (see tools/prep_mesh.py), loaded on first use. Raises if the file is missing or broken.
        """
        if shape not in self.meshes:
            path = MESH_DIR / (shape + ".npz")
            (root,) = struct.unpack("<f", _npz_array(path, "proxy_root", "<f4")[1])
            textures = tuple(
                _texel_texture(path, name) for name in ("tris", "normals", "nodes")
            )
            self.meshes[shape] = (textures, int(root))
        return self.meshes[shape]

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
        pr.setUniformValue("meshTris", TRI_UNIT)
        pr.setUniformValue("meshNormals", NORMAL_UNIT)
        pr.setUniformValue("meshNodes", NODE_UNIT)
        pr.setUniformValue("hdri", HDRI_UNIT)
        pr.setUniformValue("hdriBlur", BLUR_UNIT)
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
        shape = p["shape"] if p["shape"] in S.SHAPES else S.DEFAULTS["shape"]
        textures, proxy_root = self._mesh(shape)
        for unit, tex in zip((TRI_UNIT, NORMAL_UNIT, NODE_UNIT), textures):
            tex.bind(unit, QOpenGLTexture.ResetTextureUnit)
        pr.setUniformValue("proxyRoot", proxy_root)
        pr.setUniformValue("flatFaces", 1 if p["faceted"] else 0)
        pr.setUniformValue("yaw", math.radians(p["rotation"]))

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
        light_full = [0.0, 0.0, 0.0]
        for i in range(S.LIGHT_COUNT):
            n = i + 1
            power = p[S.lkey(n, "power")] * p[S.lkey(n, "on")]
            col = [c * power for c in lin(p[S.lkey(n, "color")])]
            direction = S.light_dir(p[S.lkey(n, "az")], p[S.lkey(n, "el")])
            for k in range(3):
                ground_light[k] += col[k] * max(direction[1], 0.0) * 0.6
            light_full = [a + b for a, b in zip(light_full, col)]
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
        emit = [c * p["emission"] for c in lin(p["emission_color"] or albedo_hex)]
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
            ("specTint", lin(p["spec_tint"])),
            ("coatTint", lin(p["coat_tint"])),
            ("sheenTint", lin(p["sheen_tint"])),
            ("emitCol", emit),
            ("toonShadow", lin(p["toon_shadow"])),
            ("lightFull", light_full),
        ):
            pr.setUniformValue(name, _v3(vec))
        for i, (c, s, _) in enumerate(S.OBJECTS):
            pr.setUniformValue("objs[%d]" % i, QVector4D(c[0], c[1], c[2], s))
        for name, val in (
            ("tanHalf", S.TAN_HALF_FOV),
            ("ambient", p["ambient"]),
            ("fog", p["fog"]),
            ("flatView", p["flat"]),
            ("aoStrength", p["ao"]),
            ("fogStart", S.fog_start()),
            ("metal", p["metallic"]),
            ("rough", p["roughness"]),
            ("ior", p["ior"]),
            ("alphav", p["alpha"]),
            ("diffRough", p["diffuse_rough"]),
            ("wrapv", p["wrap"]),
            ("sssv", p["sss"]),
            ("sssRadius", p["sss_radius"]),
            ("specv", p["specular"]),
            ("glass", p["glass"]),
            ("glassDensity", p["glass_density"]),
            ("coatv", p["coat"]),
            ("coatRough", p["coat_rough"]),
            ("coatIor", p["coat_ior"]),
            ("sheenv", p["sheen"]),
            ("sheenRough", p["sheen_rough"]),
            ("filmNm", p["film"]),
            ("filmIor", p["film_ior"]),
            ("toon", p["toon"]),
            ("toonSoft", p["toon_soft"]),
            ("toonPos", p["toon_pos"]),
            ("toonSpecSize", p["toon_spec_size"]),
            ("toonSpecHard", p["toon_spec_hard"]),
            ("toonRim", p["toon_rim"]),
            ("groundReflect", p["ground_reflect"]),
            ("groundRough", p["ground_rough"]),
        ):
            pr.setUniformValue(name, float(val))  # bool/int params coerce to 0.0/1.0
        self._tone_uniforms(pr, p)
        pr.setUniformValue("aaGrid", 2 if p["aa"] else 1)
        pr.setUniformValue("groundOn", 1 if p["ground_on"] else 0)
        pr.setUniformValue("thinWall", 1 if p["thin_wall"] else 0)
        for name, on in zip(("traceObj", "traceGround"), _traced(p)):
            pr.setUniformValue(name, 1 if on else 0)
        pr.setUniformValue("toonBands", int(round(min(max(p["toon_bands"], 2), 6))))
