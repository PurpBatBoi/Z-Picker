// Shared scene, lighting and tracing functions. Not a complete shader: gpu.py prepends
// the #version line and `#define NOBJ`, then color.glsl, then this, then one of the *.frag entry points.
out vec4 outColor;
uniform vec2 res;
uniform int shape;
uniform float yaw;
uniform vec3 camPos, camFwd, camRight, camUp;
uniform float tanHalf;
uniform sampler3D meshSdf;  // mesh shapes (shape 6): signed distance grid over the cube [-meshHalf, meshHalf]^3
uniform float meshHalf;
uniform sampler3D meshNormals;  // mesh shapes: nearest triangle's normal (local space), for flat faces
uniform int flatFaces;          // 1 = flat faces: meshes use those face normals, built-in shapes facets
uniform float facets;           // built-in shapes' flat faces: cells around (a multiple of 4)
uniform float normalEps;    // normal estimate step: larger for mesh shapes to smooth over grid cells
uniform vec4 objs[NOBJ];  // NOBJ is defined from renderer.OBJECTS at compile time
uniform vec3 L, sunc;                 // light 1 = the sun: drawn in the sky (gradient sky only)
uniform vec3 ldir[4], lcol[4];        // per light: direction towards the light, colour * power (0 = off)
uniform vec3 lopt[4];                 // per light: shadow sharpness (0 = none), specular, rim
uniform vec3 skyTop, skyHor, gnd, groundLight, albedoObj;
uniform float ambient, wrapv, specv, rough, fog, reflectv, toon, flatView, aoStrength;
uniform float emitv;                  // emission: the shapes glow in their own colour
uniform float sssv, sssRadius;      // subsurface scattering: amount, how far light travels inside
uniform float metal;                  // metallic: no diffuse, reflections in the shape's colour
uniform float glass, ior, glassDensity;  // transparency, index of refraction, colour depth
uniform sampler2D hdri;               // environment image (equirectangular), when hdriOn == 1
uniform int hdriOn;
uniform float hdriStrength, hdriRot, hdriLod;  // brightness, turn (fraction of a circle), blur level for ambient
uniform float groundReflect, groundRough;
uniform float fogStart;  // camera distance where depth fog begins
uniform float lightRef;  // brightness of a surface lit by everything (toon tone reference)
uniform vec2 origin;     // window position of the preview's lower-left corner
uniform int aaGrid;     // supersamples per axis: 1 = no anti-aliasing
uniform int toonBands;  // 2..6

// Square pyramid, base edge PYRAMID_BASE (renderer.py) on y = -1, apex at y = 1. Inigo Quilez's
// formula plus the distance to the base square, which his version leaves out.
float pyramid(vec3 q) {
    const float s = 1.7, h = 2.0 / s, m2 = h * h + 0.25;
    vec3 p = vec3(abs(q.x), q.y + 1.0, abs(q.z)) / s;
    p.xz = vec2(max(p.x, p.z), min(p.x, p.z)) - 0.5;
    vec3 f = vec3(p.z, h * p.y - 0.5 * p.x, h * p.x + 0.5 * p.y);
    float k = max(-f.x, 0.0);
    float t = clamp((f.y - 0.5 * p.z) / (m2 + 0.25), 0.0, 1.0);
    float a = m2 * (f.x + k) * (f.x + k) + f.y * f.y;
    float b = m2 * (f.x + 0.5 * t) * (f.x + 0.5 * t) + (f.y - m2 * t) * (f.y - m2 * t);
    float d2 = min(f.y, -f.x * m2 - f.y * 0.5) > 0.0 ? 0.0 : min(a, b);
    float faces = sqrt((d2 + f.z * f.z) / m2);
    float base = length(vec3(max(p.x, 0.0), p.y, max(p.z, 0.0)));
    return min(faces, base) * sign(max(f.z, -p.y)) * s;
}
// Smooth cubic B-spline sample of the mesh grid from 8 trilinear fetches (Sigg & Hadwiger). Its
// gradient is continuous across grid cells, where trilinear's jumps: normals taken from trilinear
// samples show the grid as ripples and steps on flat planes.
float meshCubic(vec3 uv) {
    vec3 size = vec3(textureSize(meshSdf, 0));
    vec3 x = uv * size - 0.5, i = floor(x), f = x - i;
    vec3 w0 = (1.0 - f) * (1.0 - f) * (1.0 - f) / 6.0;
    vec3 w1 = (3.0 * f * f * f - 6.0 * f * f + 4.0) / 6.0;
    vec3 w3 = f * f * f / 6.0;
    vec3 w2 = 1.0 - w0 - w1 - w3;
    vec3 g0 = w0 + w1, g1 = w2 + w3;
    vec3 h0 = (i - 0.5 + w1 / g0) / size, h1 = (i + 1.5 + w3 / g1) / size;
    // textureLod: no implicit derivatives, which are undefined inside the ray-marching loops
    float a = mix(textureLod(meshSdf, vec3(h1.x, h1.y, h1.z), 0.0).r, textureLod(meshSdf, vec3(h0.x, h1.y, h1.z), 0.0).r, g0.x);
    float b = mix(textureLod(meshSdf, vec3(h1.x, h0.y, h1.z), 0.0).r, textureLod(meshSdf, vec3(h0.x, h0.y, h1.z), 0.0).r, g0.x);
    float c = mix(textureLod(meshSdf, vec3(h1.x, h1.y, h0.z), 0.0).r, textureLod(meshSdf, vec3(h0.x, h1.y, h0.z), 0.0).r, g0.x);
    float d = mix(textureLod(meshSdf, vec3(h1.x, h0.y, h0.z), 0.0).r, textureLod(meshSdf, vec3(h0.x, h0.y, h0.z), 0.0).r, g0.x);
    return mix(mix(a, b, g0.y), mix(c, d, g0.y), g0.z);
}
bool smoothMesh = false;  // set while estimating normals: cubic samples there, trilinear for marching
// Baked mesh: grid sample. Outside the grid, a lower bound that meets the sample at its edge.
float meshShape(vec3 q) {
    vec3 c = clamp(q, -meshHalf * 0.995, meshHalf * 0.995);
    float outside = length(q - c);
    vec3 uv = c / (2.0 * meshHalf) + 0.5;
    float d = smoothMesh ? meshCubic(uv) : textureLod(meshSdf, uv, 0.0).r;
    return max(d - outside, outside);
}
float shp(vec3 q) {
    if (shape == 5) return pyramid(q);
    if (shape == 6) return meshShape(q);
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
// Flat shading for mesh shapes: the baked normal of the nearest triangle at p, turned to world space.
// Returns vec3(0) where the grid has no clear normal (opposite faces blend in thin parts).
vec3 meshFaceNormal(vec3 p) {
    float c = cos(yaw), s = sin(yaw), best = 1e9;
    vec3 q = vec3(0.0);
    for (int i = 0; i < NOBJ; i++) {  // the nearest shape's local position
        vec3 v = (p - objs[i].xyz) / objs[i].w;
        if (dot(v, v) < best) { best = dot(v, v); q = vec3(v.x * c + v.z * s, v.y, -v.x * s + v.z * c); }
    }
    vec3 uv = clamp(q, -meshHalf * 0.995, meshHalf * 0.995) / (2.0 * meshHalf) + 0.5;
    vec3 nl = textureLod(meshNormals, uv, 0.0).xyz;
    if (dot(nl, nl) < 0.04) return vec3(0.0);
    return normalize(vec3(c * nl.x - s * nl.z, nl.y, s * nl.x + c * nl.z));
}
// Flat faces for the built-in shapes: snap the normal to the centre of its cell on a latitude-longitude
// grid in the shape's own frame, like a low-poly UV sphere: `facets` cells around, half as many from
// top to bottom. Cell centres include straight up/down and the four sides, so cylinder caps and cube
// faces keep their exact normals. The silhouette stays smooth; only the shading is faceted.
vec3 facetNormal(vec3 nw) {
    float c = cos(yaw), s = sin(yaw);
    vec3 n = vec3(nw.x * c + nw.z * s, nw.y, -nw.x * s + nw.z * c);  // into the shape's frame
    float around = 6.2831853 / facets, down = 6.2831853 / facets;    // cell sizes (half as many rows)
    float phi = round(atan(n.z, n.x) / around) * around;
    float th = round(acos(clamp(n.y, -1.0, 1.0)) / down) * down;
    n = vec3(sin(th) * cos(phi), cos(th), sin(th) * sin(phi));
    return vec3(c * n.x - s * n.z, n.y, s * n.x + c * n.z);           // back to world space
}
vec3 normalAt(vec3 p) {
    if (shape == 6 && flatFaces == 1) {
        vec3 f = meshFaceNormal(p);
        if (f != vec3(0.0)) return f;
    }
    float e = normalEps;
    vec3 k0 = vec3(1, -1, -1), k1 = vec3(-1, -1, 1), k2 = vec3(-1, 1, -1), k3 = vec3(1, 1, 1);
    smoothMesh = true;
    vec3 n = (k0 * objects(p + k0 * e) + k1 * objects(p + k1 * e) + k2 * objects(p + k2 * e) + k3 * objects(p + k3 * e));
    smoothMesh = false;
    n = normalize(n);
    // the pyramid is already flat-faced; its slanted faces don't sit on the grid's rows
    if (flatFaces == 1 && shape != 6 && shape != 5) n = facetNormal(n);
    return n;
}
// How far rays leaving a surface start above it. Mesh shapes need more: their grid surface is only
// accurate to about a grid cell, and rays starting below it shadow the surface itself (striped acne).
float surfaceBias() { return max(0.01, normalEps * 4.0); }
float softShadow(vec3 p, vec3 dir, float softk) {
    // improved soft shadow (estimates the closest approach between samples): avoids the stepped
    // bands the basic version leaves, which toon shading would otherwise turn into jagged edges
    float res = 1.0, t = 0.05, ph = 1e10;
    for (int i = 0; i < 32; i++) {
        float h = objects(p + dir * t);
        if (h < 0.0) return 0.0;  // started/landed inside a shape: fully shadowed (the formula below loses h's sign)
        if (shape == 6) {
            // Mesh shapes: the basic estimate. The improved one reads the grid's small bumps in
            // successive distances as near misses, which striped concave parts (neck, chest).
            res = min(res, softk * h / t);
        } else {
            float y = h * h / (2.0 * ph);
            float d = sqrt(max(h * h - y * y, 0.0));
            res = min(res, softk * d / max(t - y, 1e-4));
        }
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

// ---- environment: the gradient sky, or an HDRI (equirectangular, top row = straight up)
vec2 hdriUv(vec3 d) {
    return vec2(atan(d.x, d.z) / 6.2831853 + 0.5 + hdriRot, acos(clamp(d.y, -1.0, 1.0)) / 3.14159265);
}
vec3 skyAt(vec3 d) {
    if (hdriOn == 1) return textureLod(hdri, hdriUv(d), 0.0).rgb * hdriStrength;
    return skyHor + (skyTop - skyHor) * pow(clamp(d.y, 0.0, 1.0), 0.55);
}
// Sky light arriving around direction n, for ambient light: a heavily blurred HDRI level (its small
// mip), or the gradient sky's average colour.
vec3 skyFill(vec3 n) {
    if (hdriOn == 1)
        return textureLod(hdri, hdriUv(normalize(vec3(n.x, max(n.y, 0.0) + 0.3, n.z))), hdriLod).rgb * hdriStrength;
    return (skyHor + skyTop) * 0.5;
}
// The sky with the glow around light 1 (the sun) but not its disc: what reflections show. The disc's
// highlight on surfaces comes from the GGX specular. An HDRI carries its own sun.
vec3 skyGlow(vec3 d) {
    if (hdriOn == 1) return skyAt(d);
    return skyAt(d) + sunc * 0.175 * pow(clamp(dot(d, L), 0.0, 1.0), 24.0);
}
vec3 skyWithSun(vec3 d) {  // the background: also the sun disc
    if (hdriOn == 1) return skyAt(d);
    return skyGlow(d) + sunc * (dot(d, L) > 0.9996 ? 3.0 : 0.0);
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
// From a point inside a shape, march to where the ray leaves it, at most tmax. Returns the distance.
float traceInside(vec3 o, vec3 d, float tmax) {
    float t = 0.0;
    for (int i = 0; i < 64; i++) {
        float h = -objects(o + d * t);  // distance to the surface from inside
        if (h < 0.001 || t > tmax) break;
        t += max(h, 0.002);
    }
    return min(t, tmax);
}

float cel(float x, float edge) { return smoothstep(edge - 0.02, edge + 0.02, x); }
const vec3 LUMA = vec3(0.2126, 0.7152, 0.0722);
const float PI = 3.14159265;

// ---- materials
// GGX (Trowbridge-Reitz) microfacet specular with Smith height-correlated visibility, times n.l. The
// PI factor matches this renderer's diffuse convention (albedo * light * n.l, without 1/PI).
float ggx(float ndl, float ndv, float ndh, float rgh) {
    float a = max(rgh * rgh, 0.002), a2 = a * a;
    float k = ndh * ndh * (a2 - 1.0) + 1.0;
    float D = a2 / (PI * k * k);
    float V = 0.5 / (ndl * sqrt(ndv * ndv * (1.0 - a2) + a2) + ndv * sqrt(ndl * ndl * (1.0 - a2) + a2) + 1e-5);
    return PI * D * V * ndl;
}
vec3 schlick(vec3 f0, float c) { return f0 + (1.0 - f0) * pow(1.0 - clamp(c, 0.0, 1.0), 5.0); }
float glassF0() { float r = (ior - 1.0) / (ior + 1.0); return r * r; }
// Reflectance at normal incidence. Shapes: a dielectric from the Specular slider (50% -> 4%, as in
// Disney's model) that Reflectivity pushes toward a mirror; metals reflect in their own colour; glass
// by its IOR. Ground: its reflectivity.
vec3 baseF0(vec3 alb, bool obj) {
    if (!obj) return vec3(groundReflect);
    vec3 f0 = mix(mix(vec3(0.08 * specv), vec3(1.0), reflectv), alb, metal);
    return mix(f0, vec3(glassF0()), glass);
}
// Share of the environment a surface reflects toward the viewer, per colour channel: Fresnel rising
// toward the silhouette (`edge` scales that rise; roughness damps it: rough surfaces have no bright
// mirror edge) times microfacet masking (Schlick-GGX, k = roughness / 2), which keeps a rough
// silhouette from turning into a thin mirror ring of compressed horizon/fog.
vec3 envReflectance(vec3 f0, float ndv, float rgh, float edge) {
    float fr = pow(1.0 - ndv, 5.0) * (1.0 - rgh) * (1.0 - rgh) * edge;
    float k = rgh * 0.5;
    return clamp((f0 + (1.0 - f0) * fr) * (ndv / (ndv * (1.0 - k) + k)), 0.0, 1.0);
}
// Light coloured by passing `dist` through glass: the shape colour is what is left after crossing
// the shape's full height (2 units) at Glass Density 1.
vec3 glassTint(float dist) { return pow(max(albedoObj, vec3(1e-3)), vec3(glassDensity * dist * 0.5)); }
// Subsurface scattering: mean free path per colour channel. Light travels further inside in the
// channels the shape colour is strong in (red in skin, green in jade).
vec3 sssMfp(vec3 alb) { return max(sssRadius * (0.2 + alb), vec3(1e-4)); }

// What a glass shape lets through to its shadow (straight through the middle, both surfaces).
vec3 glassShadow() { float t = 1.0 - glassF0(); return glass * glassTint(2.0) * t * t; }

// Direct light from the four lights plus sky/ground ambient (no reflections). Returns the diffuse
// part; `extra` gets what sits on top of reflections: GGX specular, rim and emission.
// Toon shading quantises the *total* diffuse light into toonBands tones (keeping its hue), so there
// is one consistent set of cel edges instead of a separate edge per lighting term.
vec3 lightSurface(vec3 pos, vec3 n, vec3 v, vec3 alb, bool obj, bool shadows, out vec3 extra) {
    vec3 start = pos + n * surfaceBias();
    float ao = calcAO(pos, n);
    float ndv = clamp(dot(n, v), 1e-4, 1.0);
    float shin = max(2.0 / (max(rough, 0.05) * max(rough, 0.05)) - 2.0, 2.0);  // toon highlight size
    vec3 f0 = baseF0(alb, obj);
    vec3 through = glassShadow();
    vec3 light = vec3(0.0);  // light arriving at the surface (multiplied by albedo at the end)
    extra = obj ? alb * emitv : vec3(0.0);
    for (int i = 0; i < 4; i++) {
        if (dot(lcol[i], lcol[i]) <= 0.0) continue;
        vec3 Ld = ldir[i];
        float ndl = dot(n, Ld);
        // Lift the shadow ray off the surface more at grazing angles: near the terminator a ray towards
        // the light skims the shape's own surface and returns a noisy value. Convex shapes cannot
        // shadow themselves there anyway.
        vec3 sstart = obj ? start + n * (0.1 * (1.0 - clamp(abs(ndl), 0.0, 1.0))) : start;  // ground can't self-shadow
        float sh = (shadows && lopt[i].x > 0.0) ? softShadow(sstart, Ld, lopt[i].x) : 1.0;
        float sss = obj ? sssv : 0.0;
        light += lcol[i] * diffuse(ndl) * (sh + (1.0 - sh) * through) * (1.0 - sss);  // glass: tinted shadows
        if (sss > 0.0) {
            // Subsurface scattering, approximated for real-time (GI does the true random walk): light
            // spreads past the terminator, further in the channels that scatter further, and shines
            // through thin parts by their thickness toward the light. The wrapped light keeps cast
            // shadows on the lit side but isn't self-shadowed past the terminator.
            vec3 mfp = sssMfp(alb);
            vec3 w = clamp(mfp * 4.0, 0.0, 1.0);
            vec3 wrapped = clamp((ndl + w) / (1.0 + w), 0.0, 1.0);
            light += lcol[i] * sss * wrapped * mix(1.0, sh, smoothstep(-0.1, 0.1, ndl));
            float back = clamp(0.1 - ndl, 0.0, 1.0);
            if (back > 0.0) {
                float thick = traceInside(pos - n * 0.005, Ld, 2.0);
                light += lcol[i] * sss * back * exp(-thick / mfp);
            }
        }
        if (obj) {
            float rim = pow(1.0 - ndv, 2.5) * clamp(ndl, 0.0, 1.0);
            rim = mix(rim, cel(rim, 0.25) * 0.6, toon);
            extra += (alb * 0.5 + 0.5) * lcol[i] * lopt[i].z * rim * ao;
            vec3 h = normalize(Ld + v);
            float ndh = clamp(dot(n, h), 0.0, 1.0);
            vec3 sp = schlick(f0, dot(v, h)) * ggx(clamp(ndl, 0.0, 1.0), ndv, ndh, rough) * sh;
            float lobe = pow(ndh, shin) * (ndl > 0.0 ? 1.0 : 0.0);
            sp = mix(sp, vec3(cel(lobe * cel(sh, 0.5), 0.5) * 1.4 * specv), toon);
            extra += lcol[i] * sp * lopt[i].y;
        }
    }
    vec3 bounce = gnd * (groundLight + skyFill(vec3(0.0, 1.0, 0.0)) * 0.5);
    vec3 hemi = bounce + (skyFill(n) - bounce) * clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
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
    return alb * light * (obj ? 1.0 - metal : 1.0);  // metals have no diffuse light
}

// Horizon haze on the ground plus depth fog that starts just behind the main subject.
float fogFade(float t, bool obj) {
    float fade = obj ? 0.0 : 1.0 - exp(-t * 0.035);
    return max(fade, 1.0 - exp(-max(t - fogStart, 0.0) * fog * 0.3));
}

vec3 surfaceAt(vec3 pos, int kind, out vec3 n, out vec3 alb) {
    n = vec3(0, 1, 0);
    alb = gnd;
    if (kind == 1) {
        pos.y = max(pos.y, 0.0);
        n = normalAt(pos);
        // The march stops up to ~0.01 outside the surface, by an amount that changes in bands with
        // distance. Step onto the surface, so offsets into the shape (subsurface, glass) start inside.
        pos -= n * objects(pos);
        alb = albedoObj;
    }
    return pos;
}

// A surface seen in a reflection or through glass: direct light plus a sky reflection, without
// tracing further (GLSL has no recursion). Glass shows the sky behind it.
vec3 shadeSecondary(vec3 pos, vec3 n, vec3 v, vec3 alb, bool obj) {
    vec3 extra;
    vec3 base = lightSurface(pos, n, v, alb, obj, !obj, extra);
    if (obj) base = mix(base, skyAt(-v) * glassTint(2.0), glass);
    float ndv = clamp(dot(n, v), 1e-4, 1.0);
    vec3 refl = envReflectance(baseF0(alb, obj), ndv, obj ? rough : groundRough, obj ? 1.0 : groundReflect);
    return mix(base, skyGlow(reflect(-v, n)), refl) + extra;
}

// What a reflection ray sees: the sky or the lit shapes/ground.
vec3 reflectionSample(vec3 o, vec3 rd, float tCam) {
    int rk;
    float rt = traceScene(o, rd, rk);
    if (rk == 0) return skyGlow(rd);
    vec3 rn, ralb;
    vec3 rpos = surfaceAt(o + rd * rt, rk, rn, ralb);
    return mix(shadeSecondary(rpos, rn, -rd, ralb, rk == 1), skyHor, fogFade(tCam + rt, rk == 1));
}

// Glossy reflection of the scene at pos: several rays around the mirror direction r, spread in a
// cone that widens with roughness, averaged.
vec3 tracedEnv(vec3 pos, vec3 n, vec3 r, float t, vec2 frag, float rgh) {
    vec3 t1 = normalize(cross(r, abs(r.y) < 0.99 ? vec3(0, 1, 0) : vec3(1, 0, 0)));
    vec3 t2 = cross(r, t1);
    float spread = rgh * rgh * (1.0 - toon);  // toon: crisp reflections, no grain at band edges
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
    float lum = max(dot(env, LUMA), 1e-5);
    float band = (floor(pow(lum, 1.0 / 2.2) * 4.0) + 0.5) / 4.0;
    return mix(env, env * (pow(band, 2.2) / lum), toon);
}

// What is seen through glass at pos (outward normal n, view ray d): refract in, bounce off the inside
// while the angle is too shallow to get out (total internal reflection), refract out.
vec3 refractedColor(vec3 pos, vec3 n, vec3 d, float tCam) {
    vec3 rd = refract(d, n, 1.0 / ior);
    vec3 p = pos - n * 0.005;
    vec3 tint = vec3(1.0);
    for (int k = 0; k < 4; k++) {
        float s = traceInside(p, rd, 1e3);
        p += rd * s;
        tint *= glassTint(s);
        vec3 nOut = normalAt(p);
        vec3 outD = refract(rd, -nOut, ior);
        if (dot(outD, outD) > 0.0) return tint * reflectionSample(p + nOut * 0.01, outD, tCam);
        rd = reflect(rd, -nOut);
        p -= nOut * 0.005;
    }
    return tint * reflectionSample(p, rd, tCam);  // still inside after 4 bounces: leave as is
}

// One camera sample -> display-referred colour (after exposure and tone mapping, before sRGB).
vec3 shadePixel(vec2 frag) {
    vec2 uv = frag / res * 2.0 - 1.0;
    vec3 d = normalize(camFwd + camRight * (uv.x * res.x / res.y * tanHalf) + camUp * (uv.y * tanHalf));
    int kind;
    float t = traceScene(camPos, d, kind);
    if (flatView > 0.5) return kind == 1 ? albedoObj : kind == 2 ? gnd : skyAt(d);

    vec3 col = skyWithSun(d);
    if (kind > 0) {
        vec3 n, alb, extra;
        vec3 pos = surfaceAt(camPos + d * t, kind, n, alb);
        bool obj = kind == 1;
        vec3 base = lightSurface(pos, n, -d, alb, obj, true, extra);
        if (obj && glass > 0.0) base = mix(base, refractedColor(pos, n, d, t), glass);
        float ndv = clamp(dot(n, -d), 1e-4, 1.0);
        float rgh = obj ? rough : groundRough;
        vec3 refl = envReflectance(baseF0(alb, obj), ndv, rgh, obj ? 1.0 : groundReflect);
        // Trace reflections when the material asks for them; otherwise a plain sky reflection gives the
        // faint Fresnel sheen every dielectric has (none in toon shading).
        bool traced = obj ? (reflectv > 0.0 || metal > 0.0 || glass > 0.0) : groundReflect > 0.0;
        vec3 r = reflect(d, n);
        vec3 env = traced ? tracedEnv(pos, n, r, t, frag, rgh) : skyGlow(r);
        if (!traced) refl *= 1.0 - toon;
        col = mix(mix(base, env, refl) + extra, skyHor, fogFade(t, obj));
    }
    return toDisplay(col);
}
