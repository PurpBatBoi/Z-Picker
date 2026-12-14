// Shared scene, lighting and tracing functions. Not a complete shader: gpu.py prepends
// the #version line and `#define NOBJ`, then appends one of the *.frag entry points.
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
