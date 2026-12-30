// Shared scene, lighting and tracing functions. Not a complete shader: gpu.py prepends the #version
// line, `#define NOBJ`, `#define TEX_W` and `#define TEX_SHIFT`, then color.glsl, then this, then one
// of the *.frag entry points.
layout(location = 0) out vec4 outColor;
uniform vec2 res;
uniform float yaw;
uniform vec3 camPos, camFwd, camRight, camUp;
uniform float tanHalf;
// The shape: a triangle mesh in its own frame, packed by tools/prep_mesh.py into float textures
// TEX_W texels wide, read with texelFetch. meshTris: 3 texels per triangle (v0, v1 - v0, v2 - v0);
// meshNormals: 3 per triangle (the smooth normal at each corner); meshNodes: 4 per inner BVH node.
uniform sampler2D meshTris, meshNormals, meshNodes;
uniform sampler2D visBuf;  // the visibility pass's result, aaGrid x aaGrid texels per pixel (cameraHit)
// the camera samples' surfaceRays results (rays.frag): shadow, thickness and ambient occlusion
uniform sampler2D raysShadow, raysThick, raysAo;
uniform int proxyRoot;    // root node of the mesh's simplified copy, for shadow and AO rays
uniform int flatFaces;    // 1 = flat faces: shade with each triangle's own normal
uniform vec4 objs[NOBJ];  // NOBJ is defined from scene.OBJECTS at compile time
uniform vec3 L, sunc;                 // light 1 = the sun: drawn in the sky (gradient sky only)
uniform vec3 ldir[4], lcol[4];        // per light: direction towards the light, colour * power (0 = off)
uniform vec3 lopt[4];                 // per light: shadow sharpness (0 = none), specular, rim
uniform vec3 skyTop, skyHor, gnd, groundLight, albedoObj;
uniform vec3 skyTopOklab, skyHorOklab;  // the sky colours as OKLab cube roots (oklabRootsToLinear)
uniform float ambient, fog, flatView, aoStrength;
// The shapes' material, after Blender's Principled BSDF; albedoObj is its base colour. The
// features a material doesn't use are compiled out: gpu.py defines COAT, SHEEN, FILM, SSS, TOON
// and WALK (transmission or alpha) as 1 only when they are on.
uniform float metal, rough, ior;   // metallic, roughness, index of refraction
uniform float diffRough;           // Blender's separate Diffuse > Roughness input
uniform float alphav;              // 1 = opaque, 0 = invisible (see-through without bending light)
uniform int thinWall;              // 1 = transmission through a thin shell: no bending
uniform float sssv, sssScale, sssAniso;
uniform vec3 sssRadius;            // RGB scattering distance, scaled by sssScale
uniform float specv;               // specular IOR level: 0.5 = the IOR's own reflectance
uniform float envReflections;      // environment reflection toggle; direct light specular is separate
uniform vec3 specTint;             // colour of dielectric reflections; edge colour of metals
uniform int specMulti;             // 1 = Multiscatter GGX, 0 = single-scattering GGX
uniform float specAniso, specRotation;
uniform float glass;               // transmission weight
uniform float coatv, coatRough, coatIor;
uniform vec3 coatTint;
uniform float sheenv, sheenRough;
uniform vec3 sheenTint;
uniform vec3 emitCol;              // emission colour times strength
uniform float filmNm, filmIor;     // thin film thickness (nanometres, 0 = none) and IOR
// Toon shading: the lights' direct diffuse light in toonBands flat tones; ambient light stays smooth.
uniform float toon, toonSoft, toonPos, toonSpecSize, toonSpecHard, toonRim;
uniform int toonBands;             // 2..6
uniform vec3 toonShadow;           // the deepest tone, as a share of full light
uniform vec3 lightFull;            // the light on a surface facing every light at once (the tones' reference)
uniform sampler2D hdri, hdriBlur;     // environment image (equirectangular) and a blurred copy, when hdriOn == 1
uniform int hdriOn;
uniform float hdriStrength, hdriRot;  // brightness, turn (fraction of a circle)
uniform float groundReflect, groundRough;
uniform int groundOn;    // 1 = the ground plane is there
// The fast renderer traces reflection rays for the shapes' base layer / for the ground (TRACED
// variant only); otherwise they reflect the sky alone.
uniform int traceObj, traceGround;
uniform float fogStart;  // camera distance where depth fog begins
uniform vec2 origin;     // window position of the preview's lower-left corner
uniform int aaGrid;     // supersamples per axis: 1 = no anti-aliasing

const float SURFACE_BIAS = 0.002;  // how far rays leaving a surface start above it

// What a ray hit: kind 0 = nothing (the sky), 1 = a shape, 2 = the ground; t = its distance.
// n = the shading normal, ng = the triangle's own normal; both point out of the shape, in world space.
struct Hit { float t; int kind; vec3 n, ng; };

// Per-sample turn of the fast renderer's ray patterns (shadows, AO, glossy reflections), set in
// shadePixel: neighbouring pixels and anti-aliasing samples use different rays, so the patterns
// blend into fine grain instead of repeating as visible steps.
float jitter = 0.0;
// Where on its ring of the spiral each surfaceRays ray lies (0..1). rays.frag shifts it, with
// jitter, for each batch of rays it adds to the camera samples.
float ringOffset = 0.5;

void basis(vec3 n, out vec3 t1, out vec3 t2) {  // two unit vectors perpendicular to n and each other
    t1 = normalize(cross(n, abs(n.y) < 0.99 ? vec3(0, 1, 0) : vec3(1, 0, 0)));
    t2 = cross(n, t1);
}
// Heitz's GGX visible-normal sampling, shared by the fast renderer and path tracer.
void materialBasis(vec3 n, float rotation, out vec3 t, out vec3 b) {
    basis(n, t, b);
    float a = 6.2831853 * rotation, c = cos(a), s = sin(a);
    vec3 oldT = t;
    t = oldT * c + b * s;
    b = b * c - oldT * s;
}
vec2 ggxAlphas(float rgh, float anisotropy) {
    float alpha = max(rgh * rgh, 0.002);
    float aspect = sqrt(max(1.0 - 0.9 * clamp(anisotropy, 0.0, 1.0), 0.1));
    return vec2(alpha / aspect, alpha * aspect);
}
vec3 sampleGgxVndf(vec3 n, vec3 v, float rgh, float anisotropy, float rotation,
                   float u1, float u2) {
    vec3 t1, t2;
    materialBasis(n, rotation, t1, t2);
    vec2 alpha = ggxAlphas(rgh, anisotropy);
    vec3 vl = vec3(dot(v, t1), dot(v, t2), max(dot(v, n), 1e-4));
    vec3 vh = normalize(vec3(alpha * vl.xy, vl.z));
    float lensq = vh.x * vh.x + vh.y * vh.y;
    vec3 p1 = lensq > 1e-8 ? vec3(-vh.y, vh.x, 0.0) / sqrt(lensq) : vec3(1.0, 0.0, 0.0);
    vec3 p2 = cross(vh, p1);
    float radius = sqrt(u1), phi = 6.2831853 * u2;
    float a = radius * cos(phi), b = radius * sin(phi);
    float s = 0.5 * (1.0 + vh.z);
    b = mix(sqrt(max(1.0 - a * a, 0.0)), b, s);
    vec3 nh = a * p1 + b * p2 + sqrt(max(1.0 - a * a - b * b, 0.0)) * vh;
    vec3 hl = normalize(vec3(alpha * nh.xy, max(nh.z, 0.0)));
    return normalize(t1 * hl.x + t2 * hl.y + n * hl.z);
}
vec3 sampleCosineHemisphere(vec3 n, float u1, float u2) {
    float radius = sqrt(u1), phi = 6.2831853 * u2;
    vec3 t1, t2;
    basis(n, t1, t2);
    return normalize(n * sqrt(max(1.0 - u1, 0.0))
                     + radius * (t1 * cos(phi) + t2 * sin(phi)));
}
vec4 texel(sampler2D tex, int i) { return texelFetch(tex, ivec2(i & (TEX_W - 1), i >> TEX_SHIFT), 0); }

// Distance at which the ray o + d t (inv = 1 / d) enters the box lo..hi, or 1e30 if it misses the box
// before tmax.
float boxEntry(vec3 o, vec3 inv, vec3 lo, vec3 hi, float tmax) {
    vec3 a = (lo - o) * inv, b = (hi - o) * inv;
    vec3 lo3 = min(a, b), hi3 = max(a, b);
    float t0 = max(max(lo3.x, lo3.y), max(lo3.z, 0.0));
    float t1 = min(min(hi3.x, hi3.y), min(hi3.z, tmax));
    return t0 <= t1 ? t0 : 1e30;
}
// Test triangles first .. first + count - 1 against the ray o + d t (Moller-Trumbore). The nearest
// hit with 1e-5 < t < tmax lowers tmax and sets tri and uv. Returns whether any triangle was hit.
// cull: 1 = only front faces count (det > 0: the ray goes in through the triangle's outward side),
// -1 = only back faces (the ray comes out), 0 = both.
bool leafHit(vec3 o, vec3 d, int first, int count, int cull, inout float tmax, inout int tri, inout vec2 uv) {
    bool hit = false;
    for (int k = first; k < first + count; k++) {
        vec3 v0 = texel(meshTris, 3 * k).xyz;
        vec3 e1 = texel(meshTris, 3 * k + 1).xyz, e2 = texel(meshTris, 3 * k + 2).xyz;
        vec3 pv = cross(d, e2);
        float det = dot(e1, pv);
        if (cull == 0 ? abs(det) < 1e-12 : det * float(cull) < 1e-12) continue;  // parallel, or culled
        float id = 1.0 / det;
        vec3 tv = o - v0, qv = cross(tv, e1);
        float u = dot(tv, pv) * id, v = dot(d, qv) * id, t = dot(e2, qv) * id;
        if (u < 0.0 || v < 0.0 || u + v > 1.0 || t <= 1e-5 || t >= tmax) continue;
        tmax = t;
        tri = k;
        uv = vec2(u, v);
        hit = true;
    }
    return hit;
}
// A shape's surface at distance t: triangle tri at barycentric coordinates uv, its normals turned back
// to world space (the shapes' frames differ only in place and scale).
Hit meshHit(float t, int tri, vec2 uv) {
    float c = cos(yaw), s = sin(yaw);
    vec3 ng = normalize(cross(texel(meshTris, 3 * tri + 1).xyz, texel(meshTris, 3 * tri + 2).xyz));
    vec3 n = ng;
    if (flatFaces == 0)
        n = normalize(texel(meshNormals, 3 * tri).xyz * (1.0 - uv.x - uv.y)
                      + texel(meshNormals, 3 * tri + 1).xyz * uv.x + texel(meshNormals, 3 * tri + 2).xyz * uv.y);
    return Hit(t, 1, vec3(c * n.x - s * n.z, n.y, s * n.x + c * n.z), vec3(c * ng.x - s * ng.z, ng.y, s * ng.x + c * ng.z));
}
// The nearest shape the ray o + d t hits for t < tmax (world space, d of unit length). Each object
// is the mesh moved to objs[i].xyz, scaled by objs[i].w and turned by yaw. The ray is moved into each
// object's frame in turn and walks the mesh's BVH there: each inner node holds its two children's
// boxes (4 texels); leaf children are tested at once, inner ones visited nearer first. One loop walks
// every object, so the compiled shader holds one copy of the walk per call, not one per object.
// Returns kind 0 and t = tmax if no shape is hit. anyHit: return at the first hit found (shadow rays).
// proxy: walk the mesh's simplified copy instead of the full mesh, for rays that need no fine detail.
// cull: 0 = every face counts. 1 = front faces only: for rays that start outside the shapes (shadows,
// ambient occlusion, reflections); one starting just inside the simplified copy (its surface is not
// exactly the mesh's) gets out without hitting it. -1 = back faces only: for rays that start just
// inside a shape and need only where they get out (subsurface thickness); one starting just outside
// the simplified copy passes its front face and still finds the way out.
// shade: find the normals at the hit (not for anyHit).
Hit objectsHit(vec3 o, vec3 d, float tmax, bool anyHit, bool proxy, int cull, bool shade) {
    float c = cos(yaw), s = sin(yaw);
    Hit h = Hit(tmax, 0, vec3(0.0, 1.0, 0.0), vec3(0.0, 1.0, 0.0));
    vec3 ld = vec3(d.x * c + d.z * s, d.y, -d.x * s + d.z * c);  // direction in the mesh's frame
    vec3 inv = 1.0 / mix(ld, vec3(1e-9), lessThan(abs(ld), vec3(1e-9)));  // no division by zero
    int tri = -1;
    vec2 uv = vec2(0.0);
    int stack[16];  // prep_mesh.py keeps the BVH shallow enough for 16 entries
    int sp = 0, node = -1, obj = -1;  // node -1: start the next object
    vec3 lo = vec3(0.0);   // ray origin in the current object's frame
    float lmax = 0.0;      // tmax there (scale 1 / objs[obj].w)
    while (true) {
        if (node < 0) {  // this object is done (or none started yet): on to the next
            if (obj >= 0) h.t = lmax * objs[obj].w;
            if (++obj >= NOBJ) break;
            vec3 v = (o - objs[obj].xyz) / objs[obj].w;
            lo = vec3(v.x * c + v.z * s, v.y, -v.x * s + v.z * c);
            lmax = h.t / objs[obj].w;
            node = proxy ? proxyRoot : 0;
        }
        vec4 l0 = texel(meshNodes, 4 * node), l1 = texel(meshNodes, 4 * node + 1);
        vec4 r0 = texel(meshNodes, 4 * node + 2), r1 = texel(meshNodes, 4 * node + 3);
        float tl = boxEntry(lo, inv, l0.xyz, l1.xyz, lmax), tr = boxEntry(lo, inv, r0.xyz, r1.xyz, lmax);
        if (tl < 1e29 && l1.w > 0.0) {  // leaf
            if (leafHit(lo, ld, int(l0.w), int(l1.w), cull, lmax, tri, uv)) {
                h.kind = 1;
                if (anyHit) break;
            }
            tl = 1e30;
        }
        if (tr < 1e29 && r1.w > 0.0) {
            if (leafHit(lo, ld, int(r0.w), int(r1.w), cull, lmax, tri, uv)) {
                h.kind = 1;
                if (anyHit) break;
            }
            tr = 1e30;
        }
        if (tl < 1e29 || tr < 1e29) {
            bool leftFirst = tl <= tr;
            if (max(tl, tr) < 1e29) stack[sp++] = int(leftFirst ? r0.w : l0.w);
            node = int(leftFirst ? l0.w : r0.w);
        } else {
            node = sp > 0 ? stack[--sp] : -1;
        }
    }
    if (anyHit || !shade || tri < 0) {
        if (h.kind == 1) h.t = lmax * objs[min(obj, NOBJ - 1)].w;
        return h;
    }
    return meshHit(h.t, tri, uv);
}
// Distance along the ray to the ground plane (y = 0), or 1e9 if it misses it or the ground is off.
float groundHit(vec3 o, vec3 d) { return groundOn == 1 && d.y < -1e-4 ? -o.y / d.y : 1e9; }
// The first surface along the ray: a shape, the ground or, kind 0, the sky. proxy: see objectsHit.
Hit traceScene(vec3 o, vec3 d, bool proxy) {
    float tg = groundHit(o, d);
    Hit h = objectsHit(o, d, tg, false, proxy, proxy ? 1 : 0, true);
    if (h.kind == 0 && tg < 1e8) h.kind = 2;  // t = tg, normal straight up
    return h;
}
// The camera ray's first surface. The visibility pass (gpu.py) rasterized the shapes, so the camera
// ray needs no BVH walk: visBuf says which object and triangle cover this sample (frag, in pixels),
// and the ray is intersected with that triangle alone. No shape there: the ground or the sky.
Hit cameraHit(vec2 frag, vec3 d) {
    float tg = groundHit(camPos, d);
    Hit h = Hit(tg, tg < 1e8 ? 2 : 0, vec3(0.0, 1.0, 0.0), vec3(0.0, 1.0, 0.0));
    int id = int(texelFetch(visBuf, ivec2(frag * float(aaGrid)), 0).r) - 1;
    if (id < 0) return h;
    int obj = id % NOBJ, tri = id / NOBJ;
    float c = cos(yaw), s = sin(yaw);
    vec3 v = (camPos - objs[obj].xyz) / objs[obj].w;  // the ray in the object's frame, as objectsHit
    vec3 o = vec3(v.x * c + v.z * s, v.y, -v.x * s + v.z * c), ld = vec3(d.x * c + d.z * s, d.y, -d.x * s + d.z * c);
    // Moller-Trumbore without the edge tests: the rasterizer already found the sample inside, up to
    // rounding, which the clamp of uv absorbs
    vec3 e1 = texel(meshTris, 3 * tri + 1).xyz, e2 = texel(meshTris, 3 * tri + 2).xyz;
    vec3 pv = cross(ld, e2), tv = o - texel(meshTris, 3 * tri).xyz, qv = cross(tv, e1);
    float det = dot(e1, pv);
    float inv = 1.0 / (abs(det) < 1e-12 ? 1e-12 : det);
    vec2 uv = max(vec2(dot(tv, pv), dot(ld, qv)) * inv, 0.0);
    uv /= max(uv.x + uv.y, 1.0);
    float t = dot(e2, qv) * inv * objs[obj].w;
    return t > 0.0 && t < tg ? meshHit(t, tri, uv) : h;
}

// Where a shadow ray toward direction l leaves a surface: just above it, and on the shapes higher at
// grazing angles. Near the terminator the smooth normal says lit where the mesh's own neighbouring
// faces block the light, and shadow rays (which walk the simplified copy, front faces only) find the
// light blocked or not depending on whether the surface lies outside or inside that copy: both draw
// the faces as jagged dark steps. Convex shapes cannot shadow themselves there anyway. The ground
// can't shadow itself.
vec3 shadowOrigin(vec3 pos, vec3 n, vec3 l, bool obj) {
    float lift = obj ? 0.1 * (1.0 - clamp(abs(dot(n, l)), 0.0, 1.0)) : 0.0;
    return pos + n * (SURFACE_BIAS + lift);
}

// Every ray one surface point needs for its direct light, traced in a single loop: the compiler
// copies the whole BVH walk into each place that traces, so one loop for all of them keeps the shader
// small and its registers free. In order:
//   ambient occlusion: `rays` short rays over the hemisphere around n (cosine-weighted); a surface
//     within AO_RADIUS darkens the point, nearer ones more. ao = the resulting factor, before
//     aoStrength (its callers apply it).
//   each light's soft shadow: `rays` shadow rays spread over a cone of radius 1 / softness radians
//     around the light (a light that size gives this penumbra). sh = share of each light that arrives.
//   each light's subsurface thickness: how far a ray toward the light travels inside the shape before
//     it gets out, at most 2. Only where light shines through from
//     behind (n.l < 0.1), and only with `shadows`: crossing the whole shape, these rays cost the most.
// Ray patterns are spirals turned by `jitter`. Lights facing away get no shadow rays: only the
// subsurface blend can use back-facing light. fine: walk the full mesh, where the
// simplified copy's coarser shape would show as wrong shadows in small details (the camera's
// surfaces, once the preview is still: see rays.frag); else its simplified copy.
const float AO_RADIUS = 0.7;
void surfaceRays(vec3 pos, vec3 n, bool obj, bool shadows, bool fine, int rays, out float ao, out vec4 sh, out vec4 thick) {
    ivec4 shadowN = ivec4(0), thickN = ivec4(0);
    for (int i = 0; i < 4; i++) {
        if (dot(lcol[i], lcol[i]) <= 0.0) continue;
        float ndl = dot(n, ldir[i]);
        if (shadows && ndl > 0.0 && lopt[i].x > 0.0) shadowN[i] = 1.0 / lopt[i].x < 0.01 ? 1 : rays;
#if SSS
        if (shadows && obj && sssv > 0.0 && ndl < 0.1) thickN[i] = 1;
#endif
    }
    int aoN = aoStrength > 0.0 ? rays : 0;
    ivec4 perLight = shadowN + thickN;
    int total = aoN + perLight.x + perLight.y + perLight.z + perLight.w;
    vec3 start = pos + n * SURFACE_BIAS;
    float occ = 0.0;
    vec4 lit = vec4(0.0);
    thick = vec4(2.0);
    for (int j = 0; j < total; j++) {
        int k = j, li = 0, count = aoN;
        vec3 o = start, d, t1, t2, axis = n;
        float tmax = 1e9, spread = 1.0;
        bool shadow = false;
        if (k >= aoN) {  // which light, and which of its rays
            k -= aoN;
            while (k >= perLight[li]) k -= perLight[li++];
            axis = ldir[li];
            shadow = k < shadowN[li];
            count = shadowN[li];
            spread = 1.0 / lopt[li].x;
        }
        if (j >= aoN && !shadow) {  // thickness: from just inside, straight toward the light
            o = pos - n * 0.005;
            d = axis;
            tmax = 2.0;
        } else {
            basis(axis, t1, t2);
            float a = jitter + 2.39996 * float(k), r = count > 1 ? sqrt((float(k) + ringOffset) / float(count)) : 0.0;
            if (shadow) {
                o = shadowOrigin(pos, n, axis, obj);
                d = normalize(axis + (t1 * cos(a) + t2 * sin(a)) * r * spread);
            } else {
                d = (t1 * cos(a) + t2 * sin(a)) * r + n * sqrt(1.0 - r * r);
                tmax = min(groundHit(o, d), AO_RADIUS);  // the ground occludes too
            }
        }
        Hit h = objectsHit(o, d, tmax, shadow, !fine, j < aoN || shadow ? 1 : -1, false);
        if (j < aoN) occ += 1.0 - h.t / AO_RADIUS;
        else if (shadow) lit[li] += h.kind == 0 ? 1.0 : 0.0;
        else thick[li] = h.t;
    }
    ao = aoN > 0 ? clamp(1.0 - occ / float(aoN), 0.0, 1.0) : 1.0;
    sh = mix(vec4(1.0), lit / vec4(max(shadowN, 1)), greaterThan(shadowN, ivec4(0)));
}
// The surfaceRays results of the camera sample at frag (in pixels), traced in advance by rays.frag
// with CAMERA_RAYS rays each (with AA: 4 x 4 samples = 16 per pixel).
#define CAMERA_RAYS (aaGrid > 1 ? 4 : 8)
void cameraRays(vec2 frag, out float ao, out vec4 shadow, out vec4 thick) {
    ivec2 at = ivec2(frag * float(aaGrid));
    shadow = texelFetch(raysShadow, at, 0);
    thick = texelFetch(raysThick, at, 0);
    ao = texelFetch(raysAo, at, 0).r;
}

// ---- environment: the gradient sky, or an HDRI (equirectangular, top row = straight up)
vec2 hdriUv(vec3 d) {
    return vec2(atan(d.x, d.z) / 6.2831853 + 0.5 + hdriRot, acos(clamp(d.y, -1.0, 1.0)) / 3.14159265);
}
const float HORIZON_BAND = 0.2;  // in d.y, the sine of the elevation
vec3 skyAt(vec3 d) {
    if (hdriOn == 1) return textureLod(hdri, hdriUv(d), 0.0).rgb * hdriStrength;
    // From the horizon colour up to the top colour, blended in OKLab. The horizon colour fades out
    // gently (no slope at the horizon, so no thin stripe of it) over about HORIZON_BAND of height:
    // half way at the top of the preview, all top colour from about 25 degrees up.
    float y = max(d.y, 0.0) / HORIZON_BAND;
    return oklabRootsToLinear(mix(skyHorOklab, skyTopOklab, 1.0 - exp(-y * y)));
}
// Sky light arriving around direction n, for ambient light: the heavily blurred HDRI, or the
// gradient sky's average colour.
vec3 skyFill(vec3 n) {
    if (hdriOn == 1)
        return textureLod(hdriBlur, hdriUv(normalize(vec3(n.x, max(n.y, 0.0) + 0.3, n.z))), 0.0).rgb * hdriStrength;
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


const vec3 LUMA = vec3(0.2126, 0.7152, 0.0722);
const float PI = 3.14159265;
float cel(float x, float edge, float w) { return smoothstep(edge - w, edge + w, x); }
float pow5(float x) { float x2 = x * x; return x2 * x2 * x; }
float f0Of(float n) { float r = (n - 1.0) / (n + 1.0); return r * r; }  // reflectance at normal incidence
float schlick1(float f0, float c) { return f0 + (1.0 - f0) * pow5(1.0 - clamp(c, 0.0, 1.0)); }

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
float ggxAnisotropic(vec3 n, vec3 l, vec3 v, vec3 h, float rgh, float anisotropy,
                     float rotation) {
    vec3 t, b;
    materialBasis(n, rotation, t, b);
    vec2 alpha = ggxAlphas(rgh, anisotropy);
    float ndl = max(dot(n, l), 1e-5), ndv = max(dot(n, v), 1e-5);
    float hT = dot(h, t), hB = dot(h, b), ndh = max(dot(n, h), 1e-5);
    float q = hT * hT / (alpha.x * alpha.x) + hB * hB / (alpha.y * alpha.y) + ndh * ndh;
    float D = 1.0 / (PI * alpha.x * alpha.y * q * q);
    float lT = dot(l, t) / ndl, lB = dot(l, b) / ndl;
    float vT = dot(v, t) / ndv, vB = dot(v, b) / ndv;
    float lambdaL = 0.5 * (sqrt(1.0 + alpha.x * alpha.x * lT * lT
                                      + alpha.y * alpha.y * lB * lB) - 1.0);
    float lambdaV = 0.5 * (sqrt(1.0 + alpha.x * alpha.x * vT * vT
                                      + alpha.y * alpha.y * vB * vB) - 1.0);
    return PI * D / (4.0 * ndv * (1.0 + lambdaL + lambdaV));
}
// Dielectric reflectance of the base layer (no tint): the IOR's Fresnel, scaled at normal incidence
// by the IOR level (0.5 = as is, 1 = twice, 0 = none at any angle).
float dielectricFresnel(float c) {
    float level = 2.0 * specv;
    return schlick1(min(f0Of(ior) * level, 1.0), c) * min(level, 1.0);
}
// Specular reflectance of the shapes' base layer toward a direction at cosine c to the normal
// (or the half vector): a tinted dielectric mixed with a metal, which reflects in the base colour
// with edges toward the specular tint. A thin film on top makes it iridescent: the light reflected
// at the film's top and bottom faces interferes (Airy summation), per colour channel at 650, 532
// and 450 nm.
vec3 baseFresnel(float c) {
    c = clamp(c, 0.0, 1.0);
    vec3 metalF = albedoObj + (specTint - albedoObj) * pow5(1.0 - c);
#if FILM
    if (filmNm > 0.0) {
        float ct = sqrt(max(1.0 - (1.0 - c * c) / (filmIor * filmIor), 0.0));  // cosine inside the film
        // amplitude reflection coefficients, signed by the phase flip at a denser medium (metals flip)
        float r12 = sign(1.0 - filmIor) * sqrt(schlick1(f0Of(filmIor), c));
        float r = (ior - filmIor) / (ior + filmIor);
        vec3 metalIn = albedoObj + (specTint - albedoObj) * pow5(1.0 - ct);
        vec3 r23 = mix(vec3(sign(filmIor - ior) * sqrt(schlick1(r * r, ct))), -sqrt(metalIn), metal);
        vec3 x = 2.0 * r12 * r23 * cos(4.0 * PI * filmIor * filmNm * ct / vec3(650.0, 532.0, 450.0));
        vec3 R = (r12 * r12 + r23 * r23 + x) / (1.0 + r12 * r12 * r23 * r23 + x);
        return clamp(R, 0.0, 1.0) * mix(specTint * min(2.0 * specv, 1.0), vec3(1.0), metal);
    }
#endif
    return mix(specTint * dielectricFresnel(c), metalF, metal);
}
// The ground: a plain dielectric of reflectance groundReflect whose edge brightening scales with it.
vec3 surfaceFresnel(float c, bool obj) {
    return obj ? baseFresnel(c) : vec3(groundReflect * (1.0 + (1.0 - groundReflect) * pow5(1.0 - clamp(c, 0.0, 1.0))));
}
// Share of the environment a layer reflects toward the viewer: Fresnel (f0 at normal incidence, fv
// at the view angle), its rise toward the silhouette damped by roughness (rough surfaces have no
// bright mirror edge), times microfacet masking (Schlick-GGX, k = roughness / 2), which keeps a rough
// silhouette from turning into a thin mirror ring of compressed horizon/fog.
vec3 envShare(vec3 f0, vec3 fv, float ndv, float rgh) {
    float k = rgh * 0.5;
    return clamp(mix(f0, fv, (1.0 - rgh) * (1.0 - rgh)) * (ndv / (ndv * (1.0 - k) + k)), 0.0, 1.0);
}
// Average single-scatter albedo fit used by Blender's GGX microfacet closure. The directional
// estimate preserves that average and is used by the Kulla-Conty multiple-scatter compensation.
float ggxAverageEscape(float rgh) {
    float p = 1.76741;
    p = p * rgh - 8.43891;
    p = p * rgh + 15.784;
    p = p * rgh - 14.398;
    p = p * rgh + 6.45221;
    p = p * rgh - 1.19722;
    p = p * rgh + 0.027803;
    p = p * rgh + 0.00568739;
    return clamp(0.806495 * exp(-1.98712 * rgh * rgh) + 0.199531 - p, 0.05, 1.0);
}
float ggxEscape(float c, float rgh) {
    return clamp(ggxAverageEscape(rgh) + 0.35 * rgh * (clamp(c, 0.0, 1.0) - 0.666667), 0.05, 1.0);
}
vec3 ggxMultipleDirect(float nl, float nv, float rgh, vec3 favg) {
    float ei = ggxEscape(nl, rgh), eo = ggxEscape(nv, rgh), ea = ggxAverageEscape(rgh);
    vec3 fms = favg * favg * ea / max(vec3(1.0) - favg * (1.0 - ea), vec3(0.02));
    return fms * ((1.0 - ei) * (1.0 - eo) * nl) / max(1.0 - ea, 1e-3);
}
vec3 ggxMultipleEnvironment(float nv, float rgh, vec3 favg) {
    float eo = ggxEscape(nv, rgh), ea = ggxAverageEscape(rgh);
    vec3 fms = favg * favg * ea / max(vec3(1.0) - favg * (1.0 - ea), vec3(0.02));
    return fms * (1.0 - eo);
}
vec3 baseFresnelAverage() {
#if FILM
    if (filmNm > 0.0) return baseFresnel(0.5);
#endif
    float level = 2.0 * specv;
    float f0d = min(f0Of(ior) * level, 1.0);
    vec3 dielectric = specTint * (f0d + (min(level, 1.0) - f0d) / 21.0);
    vec3 metalAverage = albedoObj + (specTint - albedoObj) / 21.0;
    return mix(dielectric, metalAverage, metal);
}
vec3 baseEnvShare(float ndv, float rgh) {
    if (envReflections < 0.5) return vec3(0.0);
    vec3 share = envShare(baseFresnel(1.0), baseFresnel(ndv), ndv, rgh);
    if (specMulti == 1) share += ggxMultipleEnvironment(ndv, rgh, baseFresnelAverage());
    return clamp(share, 0.0, 1.0);
}
vec3 baseMultiEnvironment(float ndv, float rgh) {
    return specMulti == 1 ? ggxMultipleEnvironment(ndv, rgh, baseFresnelAverage()) : vec3(0.0);
}
vec3 baseSpecular(vec3 n, vec3 l, vec3 v, vec3 h, float nl, float ndv, float ndh, float vdh) {
    vec3 spec = baseFresnel(vdh)
                * ggxAnisotropic(n, l, v, h, rough, specAniso, specRotation);
    if (specMulti == 1) spec += ggxMultipleDirect(nl, ndv, rough, baseFresnelAverage());
    return spec;
}
// Beer-Lambert style base-colour tint for the distance travelled through the shape; a full-height
// crossing of the two-unit shapes applies the base colour once.
vec3 glassTint(float dist) { return pow(max(albedoObj, vec3(1e-3)), vec3(dist * 0.5)); }
// What a thin-walled shape lets through, both walls together.
vec3 thinTint() { return max(albedoObj, vec3(1e-3)); }
// Subsurface scattering: mean free path per colour channel. Light travels further inside in the
// channels the shape colour is strong in (red in skin, green in jade).
vec3 sssMfp() { return max(sssRadius * sssScale, vec3(1e-4)); }
// What a shape lets through to its shadow (straight through the middle, both surfaces): light passing
// its transparent share (alpha) and its transmission.
vec3 shadowThrough() {
    float t = 1.0 - dielectricFresnel(1.0);
    vec3 trans = glass * (1.0 - metal) * (thinWall == 1 ? thinTint() : glassTint(2.0)) * t * t;
    return vec3(1.0 - alphav) + alphav * trans;
}
// Principled diffuse uses Oren-Nayar as its roughness increases, with Lambert at zero roughness.
float diffuseRoughness(vec3 l, vec3 v, float ndl, float ndv) {
    float s = dot(l, v) - ndl * ndv;
    float t = s > 0.0 ? max(max(ndl, ndv), 1e-4) : 1.0;
    return max((1.0 + diffRough * s / t) / (1.0 + 0.2878 * diffRough), 0.0);
}
#if SHEEN
// Sheen: the Charlie microfiber distribution with Neubelt's visibility, times n.l (and PI, as ggx).
float sheenLobe(float ndl, float ndv, float ndh) {
    float inv = 1.0 / max(sheenRough * sheenRough, 1e-3);
    float D = (2.0 + inv) * pow(max(1.0 - ndh * ndh, 0.0), inv * 0.5) / (2.0 * PI);
    return PI * D * ndl / (4.0 * (ndl + ndv - ndl * ndv) + 1e-4);
}
// Share of light from all around that the sheen reflects (a fit of the lobe's directional albedo).
float sheenAlbedo(float ndv) {
    float r = max(sheenRough, 0.1);
    return min(0.38 / r * pow(1.0 - ndv, 1.6 + 0.2 / (r * r)) + 0.16 * r * r, 1.0);
}
#endif
#if COAT
// Share of light under the coat that comes back out through it: tinted, minus what the coat reflects.
float coatSingle(float ndv) { return envReflections > 0.5 ? coatv * schlick1(f0Of(coatIor), ndv) : 0.0; }
float coatMulti(float ndv) {
    return envReflections > 0.5 && specMulti == 1
        ? ggxMultipleEnvironment(ndv, coatRough,
                                 vec3(coatv * (f0Of(coatIor)
                                               + (1.0 - f0Of(coatIor)) / 21.0))).x : 0.0;
}
vec3 coatThrough(float ndv) {
    float c = max(ndv, 0.05);
    vec3 absorption = pow(max(coatTint, vec3(1e-3)), vec3(coatv / c));
    return absorption * max(1.0 - coatSingle(ndv) - coatMulti(ndv), 0.0);
}
#endif
#if TOON
// The lights' direct light split into toonBands flat tones: band edges at toonPos * k / N of full
// light, softened by toonSoft; tones evenly spaced from toonShadow (the deepest) to fully lit. Lit
// parts keep the colour of the lights that reach them.
vec3 toonDirect(vec3 direct) {
    float full = max(dot(lightFull, LUMA), 1e-5);
    float r = dot(direct, LUMA) / full;  // 1 = lit by every light
    float nb = float(toonBands), w = 0.02 + toonSoft * 0.5 / nb;
    float tone = 0.0;
    for (int k = 1; k < toonBands; k++) tone += cel(r, toonPos * float(k) / nb, w) / (nb - 1.0);
    vec3 hue = mix(lightFull, direct / max(r, 1e-4), clamp(r * 4.0, 0.0, 1.0));
    return hue * mix(toonShadow, vec3(1.0), tone);
}
#endif

// The ambient light at a surface facing n, with ambient occlusion factor ao: sky from above, light
// bounced off the ground from below (no ground: sky all round).
vec3 ambientLight(vec3 n, float ao) {
    vec3 bounce = gnd * (groundLight + skyFill(vec3(0.0, 1.0, 0.0)) * 0.5);
    vec3 hemi = groundOn == 1 ? bounce + (skyFill(n) - bounce) * clamp(n.y * 0.5 + 0.5, 0.0, 1.0) : skyFill(n);
    return hemi * ambient * ao;
}

// Direct light from the four lights plus sky/ground ambient (no reflections), separated into base
// diffuse/specular, coat and top sheen layers. `extra` also carries rim and emission.
// ao: the ambient occlusion factor (aoStrength applied), amb: the ambient light arriving (see
// ambientLight), shadow, thick: what surfaceRays found there.
struct Lit { vec3 diffuse, extra, coat, sheen; };
Lit lightSurface(vec3 pos, vec3 n, vec3 v, vec3 alb, bool obj, float ao, vec3 amb, vec4 shadow, vec4 thick) {
    float ndv = clamp(dot(n, v), 1e-4, 1.0);
    vec3 through = shadowThrough();
    vec3 direct = vec3(0.0);  // the lights' diffuse light (toon shading bands this)
    Lit o = Lit(vec3(0.0), obj ? emitCol : vec3(0.0), vec3(0.0), vec3(0.0));
#if SSS
    float sss = obj ? sssv : 0.0;
    vec3 mfp = sssMfp();
    vec3 wrap = clamp(mfp * 4.0, 0.0, 1.0);
#else
    float sss = 0.0;
#endif
    // toon highlight: size as a Phong exponent, edge width from its hardness
    float shin = max(2.0 / (toonSpecSize * toonSpecSize) - 2.0, 2.0), hw = mix(0.5, 0.02, toonSpecHard);
    for (int i = 0; i < 4; i++) {
        if (dot(lcol[i], lcol[i]) <= 0.0) continue;
        vec3 Ld = ldir[i];
        float ndl = dot(n, Ld), nl = clamp(ndl, 0.0, 1.0);
        float sh = shadow[i];
        float diffuse = diffRough > 0.0 ? diffuseRoughness(Ld, v, ndl, ndv) : 1.0;
        direct += lcol[i] * nl * diffuse * (sh + (1.0 - sh) * through) * (1.0 - sss);  // tinted shadows
#if SSS
        if (sss > 0.0) {
            // Subsurface scattering, approximated for real-time (GI does the true random walk): light
            // spreads past the terminator, further in the channels that scatter further, and shines
            // through thin parts by their thickness toward the light. The wrapped light keeps cast
            // shadows on the lit side but isn't self-shadowed past the terminator.
            vec3 wrapped = clamp((ndl + wrap) / (1.0 + wrap), 0.0, 1.0);
            direct += lcol[i] * sss * wrapped * mix(1.0, sh, smoothstep(-0.1, 0.1, ndl));
            float back = clamp(0.1 - ndl, 0.0, 1.0);
            if (back > 0.0) direct += lcol[i] * sss * back * exp(-thick[i] / mfp);
        }
#endif
        if (obj) {
            float rim = pow(1.0 - ndv, 2.5) * nl;
            rim = mix(rim, cel(rim, pow(1.0 - toonRim, 2.5), hw) * 0.6, toon);
            o.extra += (alb * 0.5 + 0.5) * lcol[i] * lopt[i].z * rim * ao;
            vec3 hv = Ld + v;
            if (nl > 0.0 && dot(hv, hv) > 1e-8) {
                vec3 h = normalize(hv);
                float ndh = clamp(dot(n, h), 0.0, 1.0), vdh = dot(v, h);
                vec3 sp = baseSpecular(n, Ld, v, h, nl, ndv, ndh, vdh) * sh;
#if TOON
                float lobe = pow(ndh, shin);
                vec3 toonSpec = mix(specTint * 1.26 * specv, alb, metal);
                sp = mix(sp, toonSpec * cel(lobe * cel(sh, 0.5, 0.02), 0.5, hw), toon);
#endif
                o.extra += lcol[i] * sp * lopt[i].y;
#if SHEEN
                o.sheen += lcol[i] * sheenTint * (sheenv * sheenLobe(nl, ndv, ndh) * sh);
#endif
#if COAT
                float coatF = coatv * schlick1(f0Of(coatIor), vdh);
                float coatSpec = coatF * ggx(nl, ndv, ndh, coatRough);
                if (specMulti == 1)
                    coatSpec += ggxMultipleDirect(
                        nl, ndv, coatRough,
                        vec3(coatv * (f0Of(coatIor) + (1.0 - f0Of(coatIor)) / 21.0))).x;
                o.coat += lcol[i] * (coatSpec * sh * lopt[i].y);
#endif
            }
        }
    }
#if TOON
    direct = mix(direct, toonDirect(direct), toon);
#endif
#if SHEEN
    if (obj) o.sheen += sheenTint * sheenv * sheenAlbedo(ndv) * amb;
#endif
    // metals and transmission have no diffuse light
    o.diffuse = alb * (direct + amb) * (obj ? (1.0 - metal) * (1.0 - glass) : 1.0);
    return o;
}

// Horizon haze on the ground plus depth fog that starts just behind the main subject.
float fogFade(float t, bool obj) {
    float fade = obj ? 0.0 : 1.0 - exp(-t * 0.035);
    return max(fade, 1.0 - exp(-max(t - fogStart, 0.0) * fog * 0.3));
}

// Glossy reflection rays: one for mirrors, else a spiral over a cone around the mirror direction
// that widens with roughness (toon: always one, crisp, no grain at band edges).
int glossyCount(float rgh) { return rgh * rgh * (1.0 - toon) < 0.0064 ? 1 : (aaGrid > 1 ? 4 : 8); }
vec3 glossyRay(vec3 r, vec3 n, float rgh, int k, int count, float anisotropy, float rotation) {
    float u1 = count > 1 ? (float(k) + 0.5) / float(count) : 0.5;
    float u2 = fract(jitter / 6.2831853 + 0.618034 * float(k));
    vec3 v = -reflect(r, n);
    vec3 h = sampleGgxVndf(n, v, rgh * (1.0 - toon), anisotropy, rotation, u1, u2);
    vec3 rd = reflect(-v, h);
    return dot(rd, n) < 0.0 ? r : rd;  // reject samples that fall below the surface
}

// Each layer's share of what the camera sees at a surface (normal n, view direction v), in the
// order they stack: alpha, the coat (coat = its reflections' share; under = what it lets through),
// the base layer's reflections (refl, beneath the coat), its diffuse light and transmission.
struct Layers { vec3 under, refl; float coat; };
Layers layers(vec3 n, vec3 v, bool obj, bool traceBase) {
    float ndv = clamp(dot(n, v), 1e-4, 1.0);
    Layers l;
    l.refl = obj ? baseEnvShare(ndv, rough) : envShare(surfaceFresnel(1.0, false), surfaceFresnel(ndv, false), ndv, groundRough);
    // Untraced, a plain sky reflection gives the faint Fresnel sheen every dielectric has (none in
    // toon shading).
    if (!traceBase) l.refl *= 1.0 - toon;
    float a = obj ? alphav : 1.0;
    l.under = vec3(a);
    l.coat = 0.0;
#if COAT
    if (obj) {
        float f0 = f0Of(coatIor);
        l.under *= coatThrough(ndv);
        float coatShare = envReflections > 0.5
            ? coatv * envShare(vec3(f0), vec3(schlick1(f0, ndv)), ndv, coatRough).x : 0.0;
        if (envReflections > 0.5 && specMulti == 1)
            coatShare += ggxMultipleEnvironment(
                ndv, coatRough, vec3(coatv * (f0 + (1.0 - f0) / 21.0))).x;
        l.coat = a * clamp(coatShare, 0.0, 1.0);
    }
#endif
    return l;
}

// Direction of the camera ray through frag (in pixels from the preview's lower-left corner). Also
// sets jitter for that sample.
vec3 cameraRay(vec2 frag) {
    vec2 uv = frag / res * 2.0 - 1.0;
    jitter = 6.2832 * fract(sin(dot(frag, vec2(12.9898, 78.233))) * 43758.5453);
    return normalize(camFwd + camRight * (uv.x * res.x / res.y * tanHalf) + camUp * (uv.y * tanHalf));
}

// One camera sample -> display-referred colour (after exposure and tone mapping, before sRGB).
// Shades the surface the camera ray hits and then, in the TRACED variant, the surfaces its secondary
// rays hit: the reflections of the base layer and of the coat, what shows through transmission
// (refracted, or straight through a thin wall) and through the transparent share (straight through),
// each weighted by its share of the pixel (see layers). Every surface is traced and lit in the same
// loop: the compiler copies the whole BVH walk and lighting into every place that calls them, so one
// call of each keeps the shader small and its registers free. GLSL has no recursion: the surfaces
// that secondary rays hit show the sky in their own reflections and transmission.
vec3 shadePixel(vec2 frag) {
    vec3 d = cameraRay(frag);
    vec3 col = vec3(0.0);
    // the camera ray's surface, kept for its secondary rays
    vec3 pos0 = camPos, n0 = vec3(0.0, 1.0, 0.0);
    float t0 = 0.0, keep = 1.0;  // keep: what depth fog leaves of the secondary rays' light
    bool obj0 = false, traceBase = false;
    int nBase = 0, nCoat = 0, nTrans = 0, rays = 0;
    for (int j = -1; j < rays; j++) {  // j = -1: the camera ray
        vec3 o = camPos, rd = d, w = vec3(1.0), tint = vec3(1.0);
        int walk = 0;  // 0 = outside, 1 = inside, bending at the surface, 2 = inside, going straight
        bool reflection = false;
#if TRACED
        if (j >= 0) {
            Layers l = layers(n0, -d, obj0, traceBase);
            vec3 r = reflect(d, n0);
            o = pos0 + n0 * 0.02;
            reflection = j < nBase + nCoat;
            if (j < nBase) {
                float rgh = obj0 ? rough : groundRough;
                vec3 ms = obj0 ? baseMultiEnvironment(clamp(dot(n0, -d), 1e-4, 1.0), rgh) : vec3(0.0);
                float pms = clamp((1.0 - toon) * dot(ms, vec3(0.2126, 0.7152, 0.0722))
                                  / max(dot(l.refl, vec3(0.2126, 0.7152, 0.0722)), 1e-5), 0.0, 1.0);
                float choose = fract(jitter / 6.2831853 + 0.618034 * float(j));
                rd = choose < pms
                    ? sampleCosineHemisphere(n0, fract(0.37 * float(j) + jitter),
                                             fract(0.61 * float(j) + jitter * 0.159))
                    : glossyRay(r, n0, rgh, j, nBase, obj0 ? specAniso : 0.0,
                                obj0 ? specRotation : 0.0);
                w = l.under * l.refl / float(nBase);
            } else if (reflection) {
                float pms = 0.0;
#if COAT
                if (nCoat > 0)
                    pms = clamp(alphav * coatMulti(clamp(dot(n0, -d), 1e-4, 1.0))
                                    / max(l.coat, 1e-5), 0.0, 1.0);
#endif
                float choose = fract(jitter / 6.2831853 + 0.618034 * float(j - nBase));
                rd = choose < pms
                    ? sampleCosineHemisphere(n0, fract(0.37 * float(j) + jitter),
                                             fract(0.61 * float(j) + jitter * 0.159))
                    : glossyRay(r, n0, coatRough, j - nBase, nCoat, 0.0, 0.0);
                w = vec3(l.coat / float(nCoat));
            } else {
                o = pos0 - n0 * 0.005;
                walk = 2;
                w = vec3(1.0 - alphav);
                if (j < nBase + nCoat + nTrans) {
                    w = l.under * (1.0 - l.refl) * glass * (1.0 - metal);
                    if (thinWall == 1) tint = thinTint();
                    else {
                        vec3 microN = sampleGgxVndf(n0, -d, rough, 0.0, 0.0,
                                                    fract(jitter / 6.2831853 + 0.37),
                                                    fract(jitter / 3.1415926 + 0.61));
                        rd = refract(d, microN, 1.0 / ior);
                        if (dot(rd, n0) >= 0.0) rd = refract(d, n0, 1.0 / ior);
                        walk = 1;
                    }
                }
            }
            w *= keep;
        }
#endif
        float tt = t0;
        Hit h;
        for (int k = 0; k < 5; k++) {
            // secondary rays outside: the simplified copy is enough
            h = j < 0 ? cameraHit(frag, rd) : traceScene(o, rd, walk == 0);
            if (walk == 0 || h.kind != 1 || k == 4) break;
            // inside the shape, at its far side: out, or (glass, too shallow to get out) reflect inside
            o += rd * h.t;
            tt += h.t;
            vec3 exitN = -h.n;
            vec3 microN = walk == 1
                ? sampleGgxVndf(exitN, -rd, rough, 0.0, 0.0,
                               fract(jitter / 6.2831853 + 0.37 * float(k + 1)),
                               fract(jitter / 3.1415926 + 0.61 * float(k + 1)))
                : exitN;
            vec3 outD = walk == 1 ? refract(rd, microN, ior) : rd;
            if (walk == 1 && dot(outD, h.n) <= 0.0) outD = refract(rd, exitN, ior);
            if (walk == 1) tint *= glassTint(h.t);
            if (dot(outD, outD) > 0.0) {
                o += h.n * 0.01;
                rd = outD;
                walk = 0;
            } else {
                rd = reflect(rd, -h.n);
                o -= h.n * 0.005;
            }
        }
        if (j < 0 && flatView > 0.5) return h.kind == 1 ? albedoObj : h.kind == 2 ? gnd : skyAt(d);
        vec3 c = j < 0 ? skyWithSun(rd) : skyGlow(rd);
        if (h.kind > 0) {
            bool obj = h.kind == 1;
            vec3 pos = o + rd * h.t, n = h.n, v = -rd;
            // The camera ray's surface: its rays were traced in advance (rays.frag). Secondary rays
            // trace 1 per surface, the many per pixel average their noise. Shapes seen in
            // reflections have no shadows of their own, and no light shining through them.
            float ao;
            vec4 shadow, thick;
            if (j < 0) cameraRays(frag, ao, shadow, thick);
            else surfaceRays(pos, n, obj, !obj, false, 1, ao, shadow, thick);
            ao = pow(ao, aoStrength);
            Lit lit = lightSurface(pos, n, v, obj ? albedoObj : gnd, obj, ao, ambientLight(n, ao), shadow, thick);
#if TRACED
            bool traced = j < 0 && (obj ? traceObj : traceGround) == 1;
#else
            bool traced = false;
#endif
            Layers l = layers(n, v, obj, traced);
            float a = obj ? alphav : 1.0;
            float sheenShare = 0.0;
#if SHEEN
            if (obj) sheenShare = clamp(sheenv * sheenAlbedo(clamp(dot(n, v), 1e-4, 1.0)), 0.0, 1.0);
#endif
            c = (l.under * ((1.0 - l.refl) * lit.diffuse + lit.extra) + a * lit.coat)
                * (1.0 - sheenShare) + a * lit.sheen;
            // what isn't traced reflects / shows the sky (the camera ray's coat, transmission and
            // transparent share are always traced)
            vec3 sky = skyGlow(reflect(rd, n));
            if (!traced) c += l.under * l.refl * sky;
            if (j >= 0 && obj) {
                vec3 behind = skyAt(rd);
                c += l.coat * sky + (1.0 - a) * behind;
                c += l.under * (1.0 - l.refl) * glass * (1.0 - metal) * behind * (thinWall == 1 ? thinTint() : glassTint(2.0));
            }
            float fade = fogFade(tt + h.t, obj);
            c = mix(c, skyHor, fade);
#if TRACED
            if (j < 0) {  // the secondary rays this surface needs
                pos0 = pos;
                n0 = n;
                t0 = h.t;
                obj0 = obj;
                traceBase = traced;
                keep = 1.0 - fade;
                nBase = traced ? glossyCount(obj ? rough : groundRough) : 0;
#if COAT
                if (obj && coatv > 0.0) nCoat = glossyCount(coatRough);
#endif
#if WALK
                if (obj && glass * (1.0 - metal) > 0.0) nTrans = 1;
                rays = nBase + nCoat + nTrans + (obj && alphav < 1.0 ? 1 : 0);
#else
                rays = nBase + nCoat;
#endif
            }
#endif
        }
        if (reflection) {
            // toon: posterise reflections' brightness into 4 bands, measured perceptually and keeping
            // its hue, using each band's midpoint so dark scenes never collapse to black
            float lum = max(dot(c, LUMA), 1e-5);
            float band = (floor(pow(lum, 1.0 / 2.2) * 4.0) + 0.5) / 4.0;
            c = mix(c, c * (pow(band, 2.2) / lum), toon);
        }
        col += w * tint * c;
    }
    return toDisplay(col);
}
