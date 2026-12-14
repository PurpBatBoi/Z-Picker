"""GPU path: the same scene as renderer.py as a GLSL fragment shader. `GpuScene` draws with the
current context of the preview's QOpenGLWidget, so Qt owns all context switching (Krita's canvas is a
QOpenGLWidget too). Creating it raises if the context can't run the shader; the docker then falls back
to the numpy renderer."""
import math

import numpy as np

from PyQt5.QtGui import (QOpenGLFramebufferObject, QOpenGLFramebufferObjectFormat, QOpenGLShader, QOpenGLShaderProgram, QOpenGLVersionProfile, QOpenGLVertexArrayObject,
                         QSurfaceFormat, QVector2D, QVector3D, QVector4D)

from . import renderer as R

GL_COLOR_BUFFER_BIT, GL_TRIANGLES, GL_BLEND, GL_ONE = 0x4000, 0x0004, 0x0BE2, 1
GL_TEXTURE_2D, GL_TEXTURE0, GL_RGBA32F = 0x0DE1, 0x84C0, 0x8814

VERT = """#version 330 core
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}"""

FRAG = """#version 330 core
out vec4 outColor;
uniform vec2 res;
uniform int shape;
uniform float yaw;
uniform vec3 camPos, camFwd, camRight, camUp;
uniform float tanHalf;
uniform vec4 objs[NOBJ];  // NOBJ is defined from renderer.OBJECTS at compile time
uniform vec3 L, sunc;                 // light 1 = the sun: drawn in the sky and reflections
uniform vec3 ldir[4], lcol[4];        // per light: direction towards the light, colour * power (0 = off)
uniform vec3 lopt[4];                 // per light: shadow sharpness (0 = none), specular, rim
uniform vec3 skyTop, skyHor, gnd, groundLight, albedoObj;
uniform float ambient, wrapv, sssv, specv, rough, expo, fog, reflectv, toon, flatView, aoStrength;
uniform float fogStart;  // camera distance where depth fog begins
uniform float lightRef;  // brightness of a surface lit by everything (toon tone reference)
uniform vec2 origin;     // window position of the preview's lower-left corner
uniform int aaGrid;
uniform int toonBands;  // 2..6  // supersamples per axis: 1 = no anti-aliasing

float shp(vec3 q) {
    if (shape == 1) return (length(q / vec3(0.8, 1.0, 0.8)) - 1.0) * 0.8;
    if (shape == 2) { vec3 b = abs(q) - 0.8; return length(max(b, 0.0)) + min(max(b.x, max(b.y, b.z)), 0.0) - 0.2; }
    if (shape == 3) {
        vec2 d = vec2(length(q.xz) - 0.75, abs(q.y) - 0.85);
        return min(max(d.x, d.y), 0.0) + length(max(d, 0.0)) - 0.15;
    }
    if (shape == 4) return length(vec2(length(q.xy) - 0.68, q.z)) - 0.32;
    return length(q) - 1.0;
}
float objects(vec3 p) {
    float c = cos(yaw), s = sin(yaw), d = 1e9;
    for (int i = 0; i < NOBJ; i++) {
        vec3 v = (p - objs[i].xyz) / objs[i].w;
        d = min(d, shp(vec3(v.x * c + v.z * s, v.y, -v.x * s + v.z * c)) * objs[i].w);
    }
    return d;
}
float sceneAll(vec3 p) { return min(objects(p), p.y); }
vec3 normalAt(vec3 p) {
    const float e = 1e-3;
    vec3 k0 = vec3(1, -1, -1), k1 = vec3(-1, -1, 1), k2 = vec3(-1, 1, -1), k3 = vec3(1, 1, 1);
    return normalize(k0 * objects(p + k0 * e) + k1 * objects(p + k1 * e) + k2 * objects(p + k2 * e) + k3 * objects(p + k3 * e));
}
float softShadow(vec3 p, vec3 dir, float softk) {
    // improved soft shadow (estimates the closest approach between samples): avoids the stepped
    // bands the basic version leaves, which toon shading would otherwise turn into jagged edges
    float res = 1.0, t = 0.05, ph = 1e10;
    for (int i = 0; i < 32; i++) {
        float h = objects(p + dir * t);
        if (h < 0.0) return 0.0;  // started/landed inside a shape: fully shadowed (the formula below loses h's sign)
        float y = h * h / (2.0 * ph);
        float d = sqrt(max(h * h - y * y, 0.0));
        res = min(res, softk * d / max(t - y, 1e-4));
        ph = h;
        t += clamp(h, 0.02, 0.5);
        if (res < 0.001 || t > 20.0) break;
    }
    return clamp(res, 0.0, 1.0);
}
float calcAO(vec3 p, vec3 n) {
    if (aoStrength <= 0.0) return 1.0;
    float occ = 0.0, w = 1.0;
    for (int i = 0; i < 5; i++) {
        float h = 0.03 + 0.17 * float(i);  // probe 0.03 .. 0.71 along the normal
        // clamp: a probe inside a shape or under the ground counts as fully blocked, not as a huge
        // negative distance (that is what turned the undersides of shapes black)
        occ += (h - clamp(sceneAll(p + n * h), 0.0, h)) * w;
        w *= 0.7;
    }
    return pow(clamp(1.0 - 0.9 * occ, 0.0, 1.0), aoStrength);
}
float diffuse(float ndl) { return clamp((ndl + wrapv) / (1.0 + wrapv), 0.0, 1.0); }
vec3 skyAt(vec3 d) { return skyHor + (skyTop - skyHor) * pow(clamp(d.y, 0.0, 1.0), 0.55); }
vec3 toSrgb(vec3 c) {
    c = clamp(c, 0.0, 1.0);
    return mix(1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, c * 12.92, lessThanEqual(c, vec3(0.0031308)));
}

// March a ray through the scene. kind: 0 = sky, 1 = object, 2 = ground. Returns the hit distance.
float traceScene(vec3 o, vec3 d, out int kind) {
    float tg = d.y < -1e-4 ? -o.y / d.y : 1e9;
    float t = 0.0, tmax = min(tg, 40.0);
    kind = 0;
    for (int i = 0; i < 90; i++) {
        float dist = objects(o + d * t);
        if (dist < 0.0015 * max(t, 1.0)) { kind = 1; return t; }
        t += dist;
        if (t > tmax) break;
    }
    if (tg < 1e8) { kind = 2; return tg; }
    return 0.0;
}

vec3 skyWithSun(vec3 d) {
    float s = clamp(dot(d, L), 0.0, 1.0);
    return skyAt(d) + sunc * (0.35 * pow(s, 24.0) + (s > 0.9996 ? 6.0 : 0.0)) * 0.5;
}

float cel(float x, float edge) { return smoothstep(edge - 0.02, edge + 0.02, x); }
const vec3 LUMA = vec3(0.2126, 0.7152, 0.0722);

// Direct light from the four lights plus sky/ground ambient (no reflections).
// Toon shading quantises the *total* light reaching the surface into three tones (keeping its hue),
// so there is one consistent set of cel edges instead of a separate edge per lighting term.
vec3 lightSurface(vec3 pos, vec3 n, vec3 v, vec3 alb, bool obj, bool shadows) {
    vec3 start = pos + n * 0.01;
    float ao = calcAO(pos, n);
    float ndv = clamp(dot(n, v), 0.0, 1.0);
    float shin = max(2.0 / (max(rough, 0.05) * max(rough, 0.05)) - 2.0, 2.0);
    vec3 light = vec3(0.0);  // light arriving at the surface (multiplied by albedo at the end)
    vec3 extra = vec3(0.0);  // rim and specular, added on top
    for (int i = 0; i < 4; i++) {
        if (dot(lcol[i], lcol[i]) <= 0.0) continue;
        vec3 Ld = ldir[i];
        float ndl = dot(n, Ld);
        // Lift the shadow ray off the surface more at grazing angles: near the terminator a ray towards
        // the light skims the shape's own surface and returns a noisy value. Convex shapes cannot
        // shadow themselves there anyway.
        vec3 sstart = obj ? start + n * (0.1 * (1.0 - clamp(abs(ndl), 0.0, 1.0))) : start;  // ground can't self-shadow
        float sh = (shadows && lopt[i].x > 0.0) ? softShadow(sstart, Ld, lopt[i].x) : 1.0;
        light += lcol[i] * diffuse(ndl) * sh;
        float glow = exp(-pow((ndl - 0.05) / 0.22, 2.0)) * sh;  // saturated glow along the terminator
        light += lcol[i] * sssv * glow * pow(alb, vec3(0.6));
        if (obj) {
            float rim = pow(1.0 - ndv, 2.5) * clamp(ndl, 0.0, 1.0);
            rim = mix(rim, cel(rim, 0.25) * 0.6, toon);
            extra += (alb * 0.5 + 0.5) * lcol[i] * lopt[i].z * rim * ao;
            vec3 h = normalize(Ld + v);
            float fres = 0.04 + 0.96 * pow(1.0 - clamp(dot(h, v), 0.0, 1.0), 5.0);
            float lobe = pow(clamp(dot(n, h), 0.0, 1.0), shin) * (ndl > 0.0 ? 1.0 : 0.0);
            float sp = mix(lobe * sh * (shin + 8.0) / 25.0 * fres, cel(lobe * cel(sh, 0.5), 0.5) * 0.35, toon);
            extra += lcol[i] * sp * specv * lopt[i].y * 4.0;
        }
    }
    vec3 bounce = gnd * (groundLight + skyHor * 0.5);
    vec3 hemi = bounce + ((skyHor + skyTop) * 0.5 - bounce) * clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
    light += hemi * ambient * ao;
    if (toon > 0.0) {
        // Split the light into toonBands tones: band edges at 0.7*k/N of full light, tones evenly spaced
        // from 0.25 (deepest shadow) to 1.0 (fully lit). Two bands = a single lit/shadow edge.
        float l = max(dot(light, LUMA), 1e-5);
        float r = l / lightRef;                       // 1 = fully lit by every light
        float nb = float(toonBands);
        float tone = 0.25;
        for (int k = 1; k < toonBands; k++)
            tone += cel(r, 0.7 * float(k) / nb) * (0.75 / (nb - 1.0));
        light = mix(light, light * (tone * lightRef / l), toon);
    }
    return alb * light + extra;
}

// Horizon haze on the ground plus depth fog that starts just behind the main subject.
float fogFade(float t, bool obj) {
    float fade = obj ? 0.0 : 1.0 - exp(-t * 0.035);
    return max(fade, 1.0 - exp(-max(t - fogStart, 0.0) * fog * 0.3));
}

vec3 surfaceAt(vec3 pos, int kind, out vec3 n, out vec3 alb) {
    n = vec3(0, 1, 0);
    alb = gnd;
    if (kind == 1) { pos.y = max(pos.y, 0.0); n = normalAt(pos); alb = albedoObj; }
    return pos;
}

// What a reflection ray sees: the sky (sun disc only on smooth surfaces) or the lit shapes/ground.
vec3 reflectionSample(vec3 o, vec3 rd, float tCam) {
    int rk;
    float rt = traceScene(o, rd, rk);
    if (rk == 0) {
        float s = clamp(dot(rd, L), 0.0, 1.0);
        float disc = (s > 0.9996 ? 6.0 : 0.0) * (1.0 - smoothstep(0.05, 0.2, rough));
        return skyAt(rd) + sunc * (0.35 * pow(s, mix(24.0, 4.0, rough)) + disc) * 0.5;
    }
    vec3 rn, ralb;
    vec3 rpos = surfaceAt(o + rd * rt, rk, rn, ralb);
    return mix(lightSurface(rpos, rn, -rd, ralb, rk == 1, rk == 2), skyHor, fogFade(tCam + rt, rk == 1));
}

// One camera sample -> display-referred colour (after exposure and highlight roll-off, before sRGB).
vec3 shadePixel(vec2 frag) {
    vec2 uv = frag / res * 2.0 - 1.0;
    vec3 d = normalize(camFwd + camRight * (uv.x * res.x / res.y * tanHalf) + camUp * (uv.y * tanHalf));
    int kind;
    float t = traceScene(camPos, d, kind);
    if (flatView > 0.5) return kind == 1 ? albedoObj : kind == 2 ? gnd : skyAt(d);

    vec3 col = skyWithSun(d);
    if (kind > 0) {
        vec3 n, alb;
        vec3 pos = surfaceAt(camPos + d * t, kind, n, alb);
        bool obj = kind == 1;
        vec3 lit = lightSurface(pos, n, -d, alb, obj, true);
        if (obj && reflectv > 0.0) {
            // Glossy reflection: average several rays spread in a cone that widens with roughness.
            vec3 r = reflect(d, n);
            vec3 t1 = normalize(cross(r, abs(r.y) < 0.99 ? vec3(0, 1, 0) : vec3(1, 0, 0)));
            vec3 t2 = cross(r, t1);
            float spread = rough * rough * (1.0 - toon);  // toon: crisp reflections, no grain at band edges
            int count = spread < 0.0064 ? 1 : (aaGrid > 1 ? 4 : 8);  // with AA: 4 rays x 4 samples = 16 per pixel
            float rot = 6.2832 * fract(sin(dot(frag, vec2(12.9898, 78.233))) * 43758.5453);  // per-pixel jitter
            vec3 env = vec3(0.0);
            for (int k = 0; k < count; k++) {
                float a = rot + 2.39996 * float(k), rad = count > 1 ? sqrt((float(k) + 0.5) / float(count)) : 0.0;
                vec3 rd = normalize(r + (t1 * cos(a) + t2 * sin(a)) * rad * spread);
                if (dot(rd, n) < 0.0) rd = r;  // keep rays above the surface
                env += reflectionSample(pos + n * 0.02, rd, t);
            }
            env /= float(count);
            // toon: posterise the reflection's brightness into 4 bands, measured perceptually and keeping
            // its hue, using each band's midpoint so dark scenes never collapse to black
            float lum = max(dot(env, vec3(0.2126, 0.7152, 0.0722)), 1e-5);
            float band = (floor(pow(lum, 1.0 / 2.2) * 4.0) + 0.5) / 4.0;
            env = mix(env, env * (pow(band, 2.2) / lum), toon);
            // Reflection amount: the slider sets it across the whole surface; a gentle Fresnel lift toward
            // the silhouette that roughness damps (rough surfaces have no bright mirror edge). At 100% it is
            // a uniform mirror instead of a dark/bright ring of reflected horizon around the edge.
            float ndv = clamp(dot(n, -d), 0.0, 1.0);
            float fr = pow(1.0 - ndv, 5.0) * (1.0 - rough) * (1.0 - rough);
            // Microfacet masking (Schlick-GGX, k = roughness / 2): on a rough surface the tiny bumps hide
            // most of the reflection at grazing angles, so the silhouette no longer becomes a thin mirror
            // ring of compressed horizon/fog. A smooth surface (roughness near 0) stays a full mirror.
            float k = rough * 0.5;
            float masking = ndv / (ndv * (1.0 - k) + k);
            lit = mix(lit, env, clamp(reflectv * mix(reflectv, 1.0, 0.5 * fr) * masking, 0.0, 1.0));
        }
        col = mix(lit, skyHor, fogFade(t, obj));
    }
    col *= expo;
    return mix(col, 0.8 + 0.2 * tanh((col - 0.8) / 0.2), greaterThan(col, vec3(0.8)));
}

void main() {
    vec2 fc = gl_FragCoord.xy - origin;  // pixel inside the preview
    // +-1/255 triangular dither hides 8-bit banding in smooth gradients
    vec2 q = fc;
    float dither = (fract(sin(dot(q, vec2(12.9898, 78.233))) * 43758.5453)
                  + fract(sin(dot(q, vec2(39.3468, 11.1353))) * 24634.6345) - 1.0) / 255.0;
    if (aaGrid <= 1) {
        outColor = vec4(toSrgb(shadePixel(fc)) + dither, 1.0);
        return;
    }
    vec3 acc = vec3(0.0);  // average in display space so edges blend the way they look
    for (int i = 0; i < aaGrid; i++)
        for (int j = 0; j < aaGrid; j++)
            acc += toSrgb(shadePixel(fc + (vec2(i, j) + 0.5) / float(aaGrid) - 0.5));
    outColor = vec4(acc / float(aaGrid * aaGrid) + dither, 1.0);
}
"""

# Path tracer: reuses every scene/lighting function of FRAG (everything before its main) and replaces
# main with one that traces full light paths. Samples are added into a float buffer (additive
# blending); rgb = summed radiance, alpha = sample count. Used for "Global illumination".
PT_MAIN = """
uniform int frameNo;  // differs every accumulation pass, seeds the random numbers
uniform int spp;      // samples per pixel per pass

uint seed;
uint pcg() {
    seed = seed * 747796405u + 2891336453u;
    uint w = ((seed >> ((seed >> 28u) + 4u)) ^ seed) * 277803737u;
    return (w >> 22u) ^ w;
}
float rnd() { return float(pcg()) * (1.0 / 4294967296.0); }
void basis(vec3 n, out vec3 t1, out vec3 t2) {
    t1 = normalize(cross(n, abs(n.y) < 0.99 ? vec3(0, 1, 0) : vec3(1, 0, 0)));
    t2 = cross(n, t1);
}
vec3 cosineDir(vec3 n) {  // cosine-weighted hemisphere sample: ideal for diffuse bounces
    vec3 t1, t2;
    basis(n, t1, t2);
    float r2 = rnd(), r = sqrt(r2), phi = 6.2831853 * rnd();
    return normalize(t1 * (r * cos(phi)) + t2 * (r * sin(phi)) + n * sqrt(max(1.0 - r2, 0.0)));
}
vec3 coneDir(vec3 axis, float spread) {  // random direction within a small cone (soft shadows, gloss)
    if (spread <= 0.0) return axis;
    vec3 t1, t2;
    basis(axis, t1, t2);
    float phi = 6.2831853 * rnd(), r = sqrt(rnd()) * spread;
    return normalize(axis + (t1 * cos(phi) + t2 * sin(phi)) * r);
}
float visible(vec3 p, vec3 dir) {  // hard visibility; softness comes from jittering the light direction
    float t = 0.02;
    for (int i = 0; i < 64; i++) {
        float h = objects(p + dir * t);
        if (h < 0.0005) return 0.0;
        t += h;
        if (t > 25.0) break;
    }
    return 1.0;
}

vec3 tracePath(vec2 frag) {
    vec2 uv = frag / res * 2.0 - 1.0;
    vec3 d = normalize(camFwd + camRight * (uv.x * res.x / res.y * tanHalf) + camUp * (uv.y * tanHalf));
    vec3 o = camPos;
    vec3 rad = vec3(0.0), thr = vec3(1.0);
    float fade0 = 0.0;
    float shin = max(2.0 / (max(rough, 0.05) * max(rough, 0.05)) - 2.0, 2.0);
    for (int b = 0; b < 4; b++) {
        int kind;
        float t = traceScene(o, d, kind);
        if (kind == 0) {  // the sky lights the scene; "Ambient light" scales how strongly
            rad += thr * (b == 0 ? skyWithSun(d) : skyAt(d) * ambient);
            break;
        }
        vec3 n, alb;
        vec3 pos = surfaceAt(o + d * t, kind, n, alb);
        bool obj = kind == 1;
        if (b == 0) fade0 = fogFade(t, obj);
        vec3 v = -d;
        float ndv = clamp(dot(n, v), 0.0, 1.0);
        float m = 0.0;  // chance of a mirror bounce: same reflection share as the fast renderer
        if (obj && reflectv > 0.0) {
            float fr = pow(1.0 - ndv, 5.0) * (1.0 - rough) * (1.0 - rough);
            float k = rough * 0.5;
            m = clamp(reflectv * mix(reflectv, 1.0, 0.5 * fr) * ndv / (ndv * (1.0 - k) + k), 0.0, 1.0);
        }
        vec3 start = pos + n * 0.01;
        vec3 direct = vec3(0.0);
        for (int i = 0; i < 4; i++) {
            if (dot(lcol[i], lcol[i]) <= 0.0) continue;
            bool shadowed = lopt[i].x > 0.0;  // shadow sharpness 0 = this light casts no shadow
            vec3 Ld = shadowed ? coneDir(ldir[i], clamp(0.25 / lopt[i].x, 0.005, 0.3)) : ldir[i];
            float ndl = dot(n, Ld);
            float vis = (shadowed && ndl > -wrapv) ? visible(start, Ld) : 1.0;
            direct += alb * lcol[i] * diffuse(ndl) * vis;
            if (b == 0) direct += pow(alb, vec3(1.6)) * lcol[i] * sssv * exp(-pow((ndl - 0.05) / 0.22, 2.0)) * vis;
            if (obj) {
                direct += (alb * 0.5 + 0.5) * lcol[i] * lopt[i].z * pow(1.0 - ndv, 2.5) * clamp(ndl, 0.0, 1.0);
                vec3 h = normalize(Ld + v);
                float fres = 0.04 + 0.96 * pow(1.0 - clamp(dot(h, v), 0.0, 1.0), 5.0);
                float sp = pow(clamp(dot(n, h), 0.0, 1.0), shin) * (ndl > 0.0 ? 1.0 : 0.0) * vis;
                direct += lcol[i] * sp * (shin + 8.0) / 25.0 * fres * specv * lopt[i].y * 4.0;
            }
        }
        rad += thr * direct * (1.0 - m);
        if (rnd() < m) {  // glossy mirror bounce (untinted, like the fast renderer's reflections)
            vec3 r = reflect(d, n);
            d = coneDir(r, rough * rough);
            if (dot(d, n) <= 0.0) d = r;
        } else {          // diffuse bounce: light picks up the surface colour (colour bleeding)
            d = cosineDir(n);
            thr *= alb;
        }
        o = start;
        if (b >= 1) {     // Russian roulette: stop dim paths early without biasing the average
            float keep = max(thr.r, max(thr.g, thr.b));
            if (rnd() > keep) break;
            thr /= keep;
        }
    }
    return mix(min(rad, vec3(16.0)), skyHor, fade0);  // clamp rare fireflies, then depth fog
}

void main() {
    vec2 fc = gl_FragCoord.xy - origin;
    seed = (uint(fc.x) * 1973u + uint(fc.y) * 9277u + uint(frameNo) * 26699u) | 1u;
    vec3 acc = vec3(0.0);
    for (int s = 0; s < spp; s++)
        acc += tracePath(floor(fc) + vec2(rnd(), rnd()));  // jitter inside the pixel = anti-aliasing
    outColor = vec4(acc, float(spp));
}
"""

# Shows the accumulated path-traced image: average, exposure, highlight roll-off, sRGB, dither.
SHOW = """#version 330 core
out vec4 outColor;
uniform sampler2D accum;
uniform vec2 origin;
uniform float expo;
vec3 toSrgb(vec3 c) {
    c = clamp(c, 0.0, 1.0);
    return mix(1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, c * 12.92, lessThanEqual(c, vec3(0.0031308)));
}
void main() {
    vec2 fc = gl_FragCoord.xy - origin;
    vec4 a = texelFetch(accum, ivec2(fc), 0);
    vec3 col = a.rgb / max(a.a, 1.0) * expo;
    col = mix(col, 0.8 + 0.2 * tanh((col - 0.8) / 0.2), greaterThan(col, vec3(0.8)));
    float dither = (fract(sin(dot(fc, vec2(12.9898, 78.233))) * 43758.5453)
                  + fract(sin(dot(fc, vec2(39.3468, 11.1353))) * 24634.6345) - 1.0) / 255.0;
    outColor = vec4(toSrgb(col) + dither, 1.0);
}"""



def _v3(a):
    return QVector3D(float(a[0]), float(a[1]), float(a[2]))


def _luma(c):
    return float(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])


def _functions(ctx):
    """GL entry points for this context. Krita's PyQt5 only ships the 2.1 and 4.1-core wrappers."""
    fmt = ctx.format()
    if (fmt.majorVersion(), fmt.minorVersion()) < (3, 3):
        raise RuntimeError("OpenGL %d.%d context; the shader needs 3.3" % (fmt.majorVersion(), fmt.minorVersion()))
    core = fmt.profile() == QSurfaceFormat.CoreProfile
    for version, profile in (((4, 1), QSurfaceFormat.CoreProfile),) if core else (((2, 1), QSurfaceFormat.NoProfile),):
        vp = QOpenGLVersionProfile()
        vp.setVersion(*version)
        vp.setProfile(profile)
        gl = ctx.versionFunctions(vp)
        if gl is not None and gl.initializeOpenGLFunctions():
            return gl
    raise RuntimeError("no usable OpenGL function table for a %s %d.%d context"
                       % ("core" if core else "compatibility", fmt.majorVersion(), fmt.minorVersion()))


def _program(vertex, fragment):
    prog = QOpenGLShaderProgram()
    if not (prog.addShaderFromSourceCode(QOpenGLShader.Vertex, vertex)
            and prog.addShaderFromSourceCode(QOpenGLShader.Fragment, fragment)
            and prog.link()):
        raise RuntimeError("shader failed: " + prog.log())
    return prog


class GpuScene:
    """Shader programs + state for drawing the scene. Construct and use only while the widget's context
    is current (initializeGL / paintGL); call destroy() before that context goes away."""

    def __init__(self, ctx):
        self.gl = _functions(ctx)
        frag = FRAG.replace("#version 330 core", "#version 330 core\n#define NOBJ %d" % len(R.OBJECTS), 1)
        self.prog = _program(VERT, frag)
        self.vao = QOpenGLVertexArrayObject()
        if not self.vao.create():
            raise RuntimeError("vertex array object unavailable")
        # Global illumination is optional: if it can't compile here the fast renderer still works.
        self.pt_prog = self.show_prog = None
        self.pt_error = None
        try:
            self.pt_prog = _program(VERT, frag[:frag.index("void main() {")] + PT_MAIN)
            self.show_prog = _program(VERT, SHOW)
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
            fmt.setInternalTextureFormat(GL_RGBA32F)  # float: sums of hundreds of samples stay exact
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
        pr.setUniformValue("shape", R.SHAPES.index(p["shape"]) if p["shape"] in R.SHAPES else 0)
        pr.setUniformValue("yaw", math.radians(R._SHAPE_YAW.get(p["shape"], 0.0)))
        ground_light = np.zeros(3)
        light_ref = 0.0
        for i in range(R.LIGHT_COUNT):
            n = i + 1
            col = lin(p[R.lkey(n, "color")]) * p[R.lkey(n, "power")] * p[R.lkey(n, "on")]
            direction = R.light_dir(p[R.lkey(n, "az")], p[R.lkey(n, "el")])
            ground_light += col * max(direction[1], 0.0) * 0.6
            light_ref += _luma(col)
            pr.setUniformValue("ldir[%d]" % i, _v3(direction))
            pr.setUniformValue("lcol[%d]" % i, _v3(col))
            pr.setUniformValue("lopt[%d]" % i, QVector3D(p[R.lkey(n, "shadow")], p[R.lkey(n, "spec")], p[R.lkey(n, "rim")]))
            if i == 0:
                pr.setUniformValue("L", _v3(direction))
                pr.setUniformValue("sunc", _v3(col))
        sky_mid = (lin(p["sky_top"]) + lin(p["sky_horizon"])) * 0.5
        light_ref = max(light_ref + _luma(sky_mid) * p["ambient"], 1e-4)
        for name, vec in (("camPos", R.CAM_POS), ("camFwd", fwd), ("camRight", right), ("camUp", up),
                          ("skyTop", lin(p["sky_top"])), ("skyHor", lin(p["sky_horizon"])),
                          ("gnd", lin(p["ground"])), ("groundLight", ground_light),
                          ("albedoObj", lin(albedo_hex))):
            pr.setUniformValue(name, _v3(vec))
        for i, (c, s, _) in enumerate(R.OBJECTS):
            pr.setUniformValue("objs[%d]" % i, QVector4D(c[0], c[1], c[2], s))
        main_center, main_scale, _ = R.OBJECTS[0]
        fog_start = float(np.linalg.norm(R.CAM_POS - np.array(main_center)) + main_scale)
        for name, val in (("tanHalf", R.TAN_HALF_FOV), ("ambient", p["ambient"]), ("wrapv", p["wrap"]),
                          ("sssv", p["sss"]), ("specv", p["specular"]), ("rough", p["roughness"]),
                          ("expo", p["exposure"]), ("fog", p["fog"]), ("reflectv", p["reflect"]),
                          ("toon", p["toon"]), ("flatView", p["flat"]), ("aoStrength", p["ao"]),
                          ("fogStart", fog_start), ("lightRef", light_ref)):
            pr.setUniformValue(name, float(val))  # bool/int params coerce to 0.0/1.0
        pr.setUniformValue("aaGrid", 2 if p["aa"] else 1)
        pr.setUniformValue("toonBands", int(round(min(max(p["toon_bands"], 2), 6))))
