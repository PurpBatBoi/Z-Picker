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
GL_DEPTH_BUFFER_BIT, GL_DEPTH_TEST, GL_R32F, GL_R16F = 0x0100, 0x0B71, 0x822E, 0x822D
GL_COLOR_ATTACHMENT0 = 0x8CE0
GL_CONSTANT_ALPHA, GL_ONE_MINUS_CONSTANT_ALPHA = 0x8003, 0x8004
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
# 4 = mesh normals, 5 = blurred HDRI, 6 = mesh BVH nodes, 7 = the visibility pass's result,
# 8..10 = the camera rays pass's results (shadow, thickness, ambient occlusion)
(
    ACCUM_UNIT,
    TRI_UNIT,
    HDRI_UNIT,
    GBUF_UNIT,
    NORMAL_UNIT,
    BLUR_UNIT,
    NODE_UNIT,
    VIS_UNIT,
) = range(8)
RAYS_UNITS = (8, 9, 10)
RAYS_SAMPLERS = ("raysShadow", "raysThick", "raysAo")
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
# Batches of camera rays (rays.frag) for each preview: the first draws at once, quick but coarse; the
# rest, one per frame after it while the preview is still, replace it and are averaged.
RAY_BATCHES = 6
# Below this roughness the fast renderer traces the shapes' reflections; rougher ones reflect the sky.
TRACE_ROUGHNESS = 0.3


def _header():
    """The start of every scene shader: version, NOBJ (the object count), TEX_W and TEX_SHIFT (its
    log2)."""
    return (
        "#version 330 core\n#define NOBJ %d\n#define TEX_W %d\n#define TEX_SHIFT %d\n"
        % (
            len(S.OBJECTS),
            TEX_W,
            TEX_W.bit_length() - 1,
        )
    )


def _fragment(parts, features=()):
    """A complete fragment shader: _header, each of FEATURES as 1 if in `features` else 0,
    color.glsl, then the shader files `parts`.
    """
    header = _header()
    header += "".join("#define %s %d\n" % (f, f in features) for f in FEATURES)
    return header + "\n".join(_shader(name) for name in ("color.glsl",) + parts)


def _traced(p):
    """(shapes, ground): whether the fast renderer traces the base layer's reflections of each."""
    shapes = (
        p["metallic"] > 0
        or p["glass"] > 0
        or (p["env_reflections"] and p["roughness"] < TRACE_ROUGHNESS and p["specular"] > 0)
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
        "TOON": p["toon"] > 0,
    }
    if fast:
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


def _oklab_roots(rgb):
    """The cube roots of the LMS cone responses OKLab is built on, of a linear sRGB colour (see
    oklabRootsToLinear in color.glsl)."""
    rows = (
        (0.4122214708, 0.5363325363, 0.0514459929),
        (0.2119034982, 0.6806995451, 0.1073969566),
        (0.0883024619, 0.2817188376, 0.6299787005),
    )
    return [max(sum(a * c for a, c in zip(row, rgb)), 0.0) ** (1 / 3) for row in rows]


def _lights(p):
    """(direction towards the light, linear colour * power: 0 if off) of each light."""
    out = []
    for n in range(1, S.LIGHT_COUNT + 1):
        power = p[S.lkey(n, "power")] * p[S.lkey(n, "on")]
        col = tuple(c * power for c in S.hex_to_linear(p[S.lkey(n, "color")]))
        out.append((S.light_dir(p[S.lkey(n, "az")], p[S.lkey(n, "el")]), col))
    return out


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
        self.vis_prog = _program(
            _header() + _shader("visibility.vert"),
            _header() + _shader("visibility.frag"),
        )
        self.vis = None  # (what it shows, framebuffer) of the visibility pass
        # (framebuffer, (what its ambient occlusion shows, what its shadows show), batches of rays
        # each holds) of the camera rays pass
        self.rays = None
        # shape name -> ((triangles, normals, BVH nodes) textures, simplified copy's root node),
        # loaded on first use
        self.meshes = {}

    def destroy(self):
        self.vao.destroy()
        for prog in (
            *self.programs.values(),
            self.show_prog,
            self.hdri_prog,
            self.vis_prog,
        ):
            if prog is not None:
                prog.removeAllShaders()
        self.programs = {}
        # framebuffers free their GL objects
        self.accum = self.gbuf = self.hdri = self.vis = self.rays = None
        for textures, _root, _count in self.meshes.values():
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
        aa = 2 if p["aa"] else 1
        # both draw: before binding the program
        vis = self._visibility(p, w * aa, h * aa)
        # the albedo view needs no rays
        rays = (
            ()
            if p["flat"]
            else self._camera_rays(p, albedo_hex, vis, w, h, aa).textures()
        )
        gl = self.gl
        gl.glViewport(x, y, w, h)
        pr = self._program("fast.frag", _features(p, True))
        pr.bind()
        self._scene_uniforms(pr, p, albedo_hex, x, y, w, h)
        units = (VIS_UNIT, *RAYS_UNITS)
        for unit, tex in zip(units, (vis.texture(), *rays)):
            gl.glActiveTexture(GL_TEXTURE0 + unit)
            gl.glBindTexture(GL_TEXTURE_2D, tex)
        self._fullscreen_triangle()
        for unit in units:
            gl.glActiveTexture(GL_TEXTURE0 + unit)
            gl.glBindTexture(GL_TEXTURE_2D, 0)
        gl.glActiveTexture(GL_TEXTURE0)  # Qt's default unit
        pr.release()

    def _camera_rays(self, p, albedo_hex, vis, w, h, aa):
        """A framebuffer with the camera rays pass (rays.frag) for a w x h preview with aa x aa
        samples per pixel: three textures, aa * w x aa * h. `vis` is the visibility pass's result for
        it. Ambient occlusion depends on the geometry, the shadows and thickness on the geometry and
        the lights: each part starts over when what it depends on changes, then gains one more batch
        of rays per call, averaged in, up to RAY_BATCHES (see rays_pending). Call before binding a
        program: this draws.
        """
        lights = tuple(
            (direction, any(col), p[S.lkey(i + 1, "shadow")])
            for i, (direction, col) in enumerate(_lights(p))
        )
        # vis[0]: shape, turn, size
        geometry = (self.vis[0], p["faceted"], p["ground_on"])
        # Only active subsurface needs back-facing light rays; diffuse and specular use the front.
        keys = (geometry + (p["ao"] > 0,), geometry + (p["sss"] > 0, lights))
        gl = self.gl
        fbo, old, done = (None, None, None) if self.rays is None else self.rays
        if fbo is None or (fbo.width(), fbo.height()) != (w * aa, h * aa):
            fmt = QOpenGLFramebufferObjectFormat()
            fmt.setInternalTextureFormat(GL_RGBA16F)
            fbo = QOpenGLFramebufferObject(w * aa, h * aa, fmt)
            fbo.addColorAttachment(fbo.size(), GL_RGBA16F)
            fbo.addColorAttachment(fbo.size(), GL_R16F)
            old = None
        # batches of rays each part (ambient occlusion, lights) holds
        done = [
            d if old is not None and k == o else 0
            for k, o, d in zip(keys, old or keys, done or (0, 0))
        ]
        # the parts to add a batch to now: those with the fewest batches, so the parts catch up and
        # one draw serves both
        batch = min(done)
        parts = [d == batch for d in done]
        if batch >= RAY_BATCHES:
            self.rays = (fbo, keys, done)
            return fbo
        self.rays = (fbo, keys, [d + 1 if on else d for d, on in zip(done, parts)])
        fbo.bind()
        gl.glViewport(0, 0, w * aa, h * aa)
        pr = self._program("rays.frag", ("SSS",) if p["sss"] > 0 else ())
        pr.bind()
        gl.glActiveTexture(GL_TEXTURE0 + VIS_UNIT)
        gl.glBindTexture(GL_TEXTURE_2D, vis.texture())
        gl.glActiveTexture(GL_TEXTURE0)
        # The other part's rays are turned off (no lights, or no ambient occlusion), and only this
        # part's textures are written.
        ao_on, lights_on = parts
        self._scene_uniforms(pr, p, albedo_hex, 0, 0, w, h)
        pr.setUniformValue("rayBatch", batch)
        if not lights_on:
            for i in range(S.LIGHT_COUNT):
                pr.setUniformValue("lcol[%d]" % i, QVector3D(0.0, 0.0, 0.0))
        if not ao_on:
            pr.setUniformValue("aoStrength", 0.0)
        targets = (lights_on, lights_on, ao_on)
        gl.glDrawBuffers(
            3, [GL_COLOR_ATTACHMENT0 + i if on else 0 for i, on in enumerate(targets)]
        )
        # Running average of batches 1 on, which replace batch 0 (see rays.frag): the new batch
        # weighs 1 / (batches so far).
        if batch > 1:
            gl.glEnable(GL_BLEND)
            gl.glBlendFunc(GL_CONSTANT_ALPHA, GL_ONE_MINUS_CONSTANT_ALPHA)
            gl.glBlendColor(0.0, 0.0, 0.0, 1.0 / batch)
        self._fullscreen_triangle()
        gl.glDisable(GL_BLEND)
        gl.glActiveTexture(GL_TEXTURE0 + VIS_UNIT)
        gl.glBindTexture(GL_TEXTURE_2D, 0)
        gl.glActiveTexture(GL_TEXTURE0)
        pr.release()
        fbo.release()  # back to the widget's framebuffer
        return fbo

    def rays_pending(self):
        """Whether the last draw left the camera rays unfinished: draw again (with the same
        params) to add another batch."""
        return self.rays is not None and min(self.rays[2]) < RAY_BATCHES

    def _visibility(self, p, w, h):
        """A w x h framebuffer holding, per camera sample, which shape triangle it sees (see
        visibility.frag): the shapes rasterized, so the camera rays need no BVH walk. Redrawn only
        when the shape, its turn or the size changes. Call before binding a program: this draws.
        """
        shape = self._shape(p)
        key = (shape, p["rotation"], w, h)
        if self.vis is not None and self.vis[0] == key:
            return self.vis[1]
        gl = self.gl
        fbo = self.vis[1] if self.vis is not None else None
        if fbo is None or (fbo.width(), fbo.height()) != (w, h):
            fmt = QOpenGLFramebufferObjectFormat()
            fmt.setInternalTextureFormat(GL_R32F)  # whole numbers up to 2^24 stay exact
            fmt.setAttachment(QOpenGLFramebufferObject.Depth)
            fbo = QOpenGLFramebufferObject(w, h, fmt)
        self.vis = (key, fbo)
        textures, _root, count = self._mesh(shape)
        fbo.bind()
        gl.glViewport(0, 0, w, h)
        gl.glClearColor(0.0, 0.0, 0.0, 0.0)
        gl.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        gl.glEnable(GL_DEPTH_TEST)
        pr = self.vis_prog
        pr.bind()
        textures[0].bind(TRI_UNIT)
        gl.glActiveTexture(GL_TEXTURE0)
        pr.setUniformValue("meshTris", TRI_UNIT)
        pr.setUniformValue("yaw", math.radians(p["rotation"]))
        pr.setUniformValue("res", QVector2D(w, h))
        pr.setUniformValue("tanHalf", float(S.TAN_HALF_FOV))
        for name, vec in zip(
            ("camPos", "camFwd", "camRight", "camUp"), (S.CAM_POS, *S.camera())
        ):
            pr.setUniformValue(name, _v3(vec))
        self.vao.bind()
        for i, (c, scale, _) in enumerate(S.OBJECTS):
            pr.setUniformValue("obj", i)
            pr.setUniformValue("objPlace", QVector4D(c[0], c[1], c[2], scale))
            gl.glDrawArrays(GL_TRIANGLES, 0, 3 * count)
        self.vao.release()
        gl.glDisable(GL_DEPTH_TEST)
        pr.release()
        fbo.release()  # back to the widget's framebuffer
        return fbo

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
        """((triangles, normals, BVH nodes) textures, root node of the simplified copy, triangle
        count of the full mesh) of a shape's mesh (see tools/prep_mesh.py), loaded on first use.
        Raises if the file is missing or broken.
        """
        if shape not in self.meshes:
            path = MESH_DIR / (shape + ".npz")
            (root,) = struct.unpack("<f", _npz_array(path, "proxy_root", "<f4")[1])
            textures = tuple(
                _texel_texture(path, name) for name in ("tris", "normals", "nodes")
            )
            # the full mesh's leaves: the triangle counts of the children of nodes before the root
            # of the simplified copy (or of all nodes, if the mesh is its own simplified copy)
            dims, nodes = _npz_array(path, "nodes", "<f4")
            nodes = memoryview(nodes).cast("f")
            end = 16 * (int(root) or dims[0] // 4)
            count = int(sum(nodes[7:end:16]) + sum(nodes[15:end:16]))
            self.meshes[shape] = (textures, int(root), count)
        return self.meshes[shape]

    @staticmethod
    def _shape(p):
        return p["shape"] if p["shape"] in S.SHAPES else S.DEFAULTS["shape"]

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
        pr.setUniformValue("visBuf", VIS_UNIT)
        for name, unit in zip(RAYS_SAMPLERS, RAYS_UNITS):
            pr.setUniformValue(name, unit)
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
        textures, proxy_root, _count = self._mesh(self._shape(p))
        # Not QOpenGLTexture.ResetTextureUnit: Qt restores the unit as GL_TEXTURE0 + GL_TEXTURE0 + u,
        # an invalid enum
        for unit, tex in zip((TRI_UNIT, NORMAL_UNIT, NODE_UNIT), textures):
            tex.bind(unit)
        self.gl.glActiveTexture(GL_TEXTURE0)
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
        for i, (direction, col) in enumerate(_lights(p)):
            n = i + 1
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
            ("skyTopOklab", _oklab_roots(lin(p["sky_top"]))),
            ("skyHorOklab", _oklab_roots(lin(p["sky_horizon"]))),
            ("gnd", lin(p["ground"])),
            ("groundLight", ground_light),
            ("albedoObj", lin(albedo_hex)),
            ("specTint", lin(p["spec_tint"])),
            ("sssRadius", lin(p["sss_radius"])),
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
            ("diffRough", p["diffuse_rough"]),
            ("ior", p["ior"]),
            ("alphav", p["alpha"]),
            ("sssv", p["sss"]),
            ("sssScale", p["sss_scale"]),
            ("sssAniso", p["sss_anisotropy"]),
            ("specv", p["specular"]),
            ("envReflections", p["env_reflections"]),
            ("specAniso", p["spec_anisotropy"]),
            ("specRotation", p["spec_rotation"]),
            ("glass", p["glass"]),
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
        pr.setUniformValue("specMulti", 1 if p["spec_distribution"] == "multi" else 0)
        self._tone_uniforms(pr, p)
        pr.setUniformValue("aaGrid", 2 if p["aa"] else 1)
        pr.setUniformValue("groundOn", 1 if p["ground_on"] else 0)
        pr.setUniformValue("thinWall", 1 if p["thin_wall"] else 0)
        for name, on in zip(("traceObj", "traceGround"), _traced(p)):
            pr.setUniformValue(name, 1 if on else 0)
        pr.setUniformValue("toonBands", int(round(min(max(p["toon_bands"], 2), 6))))
