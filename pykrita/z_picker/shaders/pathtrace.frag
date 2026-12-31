// Path tracer entry point (appended to scene.glsl). Samples are added into a float buffer
// (additive blending); rgb = summed radiance, alpha = sample count. Used for "Global illumination".
uniform int frameNo;  // differs every accumulation pass, seeds the random numbers
uniform int spp;      // samples per pixel per pass
uniform int bounces;  // surface hits per path
uniform float fireClamp;     // brightest a single path may be (removes rare bright speckles)
uniform float lsize[4];      // per light: tan of its angular radius (0 = point light, hard shadow)
uniform float aperture;      // lens radius for depth of field (0 = pinhole, everything sharp)
uniform float focusDist;     // distance along the view axis that is in focus

uint seed;
uint pcg() {
    seed = seed * 747796405u + 2891336453u;
    uint w = ((seed >> ((seed >> 28u) + 4u)) ^ seed) * 277803737u;
    return (w >> 22u) ^ w;
}
float rnd() { return float(pcg()) * (1.0 / 4294967296.0); }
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
// Shadow ray; softness comes from jittering the light direction. See-through shapes let (tinted) light through.
vec3 visible(vec3 p, vec3 dir) {
    return objectsHit(p, dir, 1e9, true, true, 1, false).kind == 1 ? shadowThrough() : vec3(1.0);
}
vec3 subsurfaceDir(vec3 axis, float g) {  // Henyey-Greenstein: positive g favors forward scattering
    float u = rnd(), c;
    if (abs(g) < 1e-3) c = 1.0 - 2.0 * u;
    else {
        float q = (1.0 - g * g) / (1.0 - g + 2.0 * g * u);
        c = clamp((1.0 + g * g - q * q) / (2.0 * g), -1.0, 1.0);
    }
    float s = sqrt(max(1.0 - c * c, 0.0)), phi = 6.2831853 * rnd();
    vec3 t1, t2;
    basis(axis, t1, t2);
    return normalize(axis * c + s * (t1 * cos(phi) + t2 * sin(phi)));
}
// Single-scattering albedo that gives multiple-scattering albedo a (Chiang et al. 2016 fit), so the
// walk's overall colour matches the shape colour.
vec3 ssAlbedo(vec3 a) {
    vec3 s = 4.09712 + 4.20863 * a - sqrt(9.59217 + 41.6808 * a + 17.7126 * a * a);
    return 1.0 - s * s;
}
// Random-walk subsurface scattering: enter through the surface at p (outward normal n), fly
// exponential distances between isotropic scattering events inside, until the walk gets out. The
// distance is sampled with one colour channel's extinction, chosen at random, and weighted by all
// three (spectral MIS). Returns false if the light was absorbed; else p and nOut are the exit point
// and its normal, and thr carries the walk's colour.
bool randomWalk(inout vec3 p, vec3 n, vec3 alb, inout vec3 thr, out vec3 nOut) {
    vec3 sigmaT = 1.0 / sssMfp();
    vec3 sigmaS = sigmaT * ssAlbedo(alb);
    vec3 d = cosineDir(-n);
    p -= n * 0.005;
    nOut = n;
    // After 128 events (bright colours scatter long) the walk leaves straight on, losing what is
    // absorbed on the way: slightly bright (~3%) where dropping it was ~7% dark. One trace call for
    // both: the compiler copies the whole BVH walk into every place that calls it.
    for (int k = 0; k <= 128; k++) {
        float u = rnd();
        float st = u < 1.0 / 3.0 ? sigmaT.r : (u < 2.0 / 3.0 ? sigmaT.g : sigmaT.b);
        float s = k < 128 ? -log(max(1.0 - rnd(), 1e-7)) / st : 1e3;
        Hit h = objectsHit(p, d, s, false, false, 0, true);
        if (h.kind == 1) {  // reached the surface first
            vec3 tr = exp(-(k < 128 ? sigmaT : sigmaT - sigmaS) * h.t);
            thr *= k < 128 ? tr / dot(tr, vec3(1.0 / 3.0)) : tr;
            p += d * h.t;
            nOut = h.n;
            p += nOut * 0.01;
            return true;
        }
        if (k == 128) break;  // no surface ahead (a mesh with holes)
        vec3 tr = exp(-sigmaT * s);
        thr *= sigmaS * tr / dot(sigmaT * tr, vec3(1.0 / 3.0));
        p += d * s;
        d = subsurfaceDir(d, sssAniso);
        float keep = max(thr.r, max(thr.g, thr.b));  // Russian roulette inside, too
        if (keep < 0.1) {
            if (rnd() > keep * 10.0) return false;
            thr /= keep * 10.0;
        }
    }
    return false;
}
vec3 glossyDir(vec3 r, vec3 n, float rgh, float anisotropy, float rotation) {
    vec3 v = -reflect(r, n);
    vec3 h = sampleGgxVndf(n, v, rgh, anisotropy, rotation, rnd(), rnd());
    vec3 d = reflect(-v, h);
    return dot(d, n) > 0.0 ? d : r;
}

vec3 tracePath(vec2 frag) {
    vec2 uv = frag / res * 2.0 - 1.0;
    vec3 d = normalize(camFwd + camRight * (uv.x * res.x / res.y * tanHalf) + camUp * (uv.y * tanHalf));
    vec3 o = camPos;
    if (aperture > 0.0) {  // thin lens: start on the lens disc, aim at the same point on the focal plane
        vec3 focus = camPos + d * (focusDist / dot(d, camFwd));
        float r = aperture * sqrt(rnd()), phi = 6.2831853 * rnd();
        o = camPos + (camRight * cos(phi) + camUp * sin(phi)) * r;
        d = normalize(focus - o);
    }
    vec3 rad = vec3(0.0), thr = vec3(1.0);
    float fade0 = 0.0;
    // Only mirror-like bounces (reflections, glass, see-through) so far: the sky shows as itself, as
    // in the fast renderer's reflections. After a diffuse bounce it lights the scene, scaled by
    // "Ambient light". Passes through a transparent share don't count as bounces (at most 4 of them).
    bool specular = true;
    int passes = 0;
    // After a diffuse bounce the simplified meshes are detailed enough, unless rays can be inside a
    // see-through shape, where they must hit its far side's back faces.
    bool proxyOk = alphav >= 1.0 && (thinWall == 0 || glass <= 0.0);
    for (int b = 0; b < bounces; b++) {
        Hit h = traceScene(o, d, proxyOk && !specular);
        if (h.kind == 0) {
            rad += thr * (b == 0 ? skyWithSun(d) : skyAt(d) * (specular ? 1.0 : ambient));
            break;
        }
        bool obj = h.kind == 1;
        vec3 n = h.n, alb = obj ? albedoObj : gnd;
        vec3 pos = o + d * h.t;
        if (b == 0) fade0 = groundHaze(h.t, obj);
        if (dot(n, d) > 0.0) n = -n;  // the far side of a see-through shape, seen from inside
        if (obj && alphav < 1.0 && rnd() >= alphav) {  // the transparent share: straight on
            o = pos + d * SURFACE_BIAS;
            if (passes++ < 4) b--;
            continue;
        }
        vec3 v = -d;
        float ndv = clamp(dot(n, v), 1e-4, 1.0);
        float rgh = obj ? rough : groundRough;
        // same reflection share as the fast renderer
        vec3 refl = obj ? baseEnvShare(ndv, rgh) : envShare(surfaceFresnel(1.0, false), surfaceFresnel(ndv, false), ndv, rgh);
        float trans = obj ? glass * (1.0 - metal) : 0.0;
        float kd = obj ? (1.0 - metal) * (1.0 - glass) : 1.0;  // diffuse share
#if SSS
        float sss = obj ? sssv : 0.0;
#else
        float sss = 0.0;
#endif
        vec3 under = vec3(1.0);  // what the coat lets through
#if COAT
        if (obj) under = coatThrough(ndv);
#endif
        vec3 start = pos + n * SURFACE_BIAS;
        vec3 direct = vec3(0.0);
        bool toonHit = false;
#if TOON
        if (b == 0 && toon > 0.0) {
            // Toon shading: the camera's surface gets the real-time renderer's toon shading of the
            // lights (lightSurface), with shadow rays toward each light's cone. Its ambient light is
            // what the bounces after it bring, as unbanded as everywhere else.
            toonHit = true;
            vec4 shadow = vec4(1.0);
            for (int i = 0; i < 4; i++) {
                if (dot(lcol[i], lcol[i]) <= 0.0) continue;
                vec3 Ld = coneDir(ldir[i], lsize[i]);
                bool clear = dot(n, Ld) > 0.0
                           && objectsHit(shadowOrigin(pos, n, Ld, obj), Ld, 1e9, true, true, 1, false).kind == 0;
                shadow[i] = clear ? 1.0 : 0.0;
            }
            // no thickness rays: subsurface light shining through is left out
            Lit lit = lightSurface(pos, n, v, alb, obj, 1.0, vec3(0.0), shadow, vec4(2.0));
            direct = under * ((1.0 - refl) * lit.diffuse + lit.extra) + lit.coat;  // emission included
        }
#endif
        float sheenShare = 0.0;
#if SHEEN
        if (obj) sheenShare = clamp(sheenv * sheenAlbedo(ndv), 0.0, 1.0);
#endif
        if (obj && !toonHit) rad += thr * under * emitCol * (1.0 - sheenShare);
        for (int i = 0; i < 4 && !toonHit; i++) {
            if (dot(lcol[i], lcol[i]) <= 0.0) continue;
            // Every light casts ray-traced shadows. Its size (the cone its rays come from) sets the
            // penumbra: a point light gives a hard shadow, a large light a soft one.
            vec3 Ld = coneDir(ldir[i], lsize[i]);
            float ndl = dot(n, Ld), nl = clamp(ndl, 0.0, 1.0);
            vec3 vis = ndl > 0.0 ? visible(shadowOrigin(pos, n, Ld, obj), Ld) : vec3(0.0);
            // diffuse; subsurface light is gathered where the random walk comes out instead
            float diffuse = diffRough > 0.0 ? diffuseRoughness(Ld, v, ndl, ndv) : 1.0;
            vec3 lit = alb * nl * diffuse * kd * (1.0 - refl) * (1.0 - sss);
            vec3 sheenDirect = vec3(0.0);
            if (obj) {
                lit += (alb * 0.5 + 0.5) * lopt[i].z * pow(1.0 - ndv, 2.5) * nl;
                vec3 hv = Ld + v;
                if (nl > 0.0 && dot(hv, hv) > 1e-8) {
                    vec3 h = normalize(hv);
                    float ndh = clamp(dot(n, h), 0.0, 1.0), vdh = dot(v, h);
                    lit += baseSpecular(n, Ld, v, h, nl, ndv, ndh, vdh) * lopt[i].y;
#if SHEEN
                    sheenDirect += sheenTint * (sheenv * sheenLobe(nl, ndv, ndh));
#endif
#if COAT
                    float coatF = coatv * schlick1(f0Of(coatIor), vdh);
                    float coatSpec = coatF * ggx(nl, ndv, ndh, coatRough);
                    if (specMulti == 1)
                        coatSpec += ggxMultipleDirect(
                            nl, ndv, coatRough,
                            vec3(coatv * (f0Of(coatIor) + (1.0 - f0Of(coatIor)) / 21.0))).x;
                    lit += coatSpec * lopt[i].y;
#endif
                }
                lit *= under;
            }
            lit *= 1.0 - sheenShare;
            direct += lcol[i] * (lit + sheenDirect) * vis;
        }
#if SHEEN
        if (obj && !toonHit)
            rad += thr * sheenTint * sheenv * sheenAlbedo(ndv) * ambientLight(n, 1.0);
#endif
        rad += thr * direct;
        o = start;
#if SHEEN
        if (obj && !toonHit && sheenShare > 0.0 && rnd() < sheenShare) {
            thr *= sheenTint;
            d = cosineDir(n);
            continue;
        }
#endif
#if COAT
        if (obj && coatv > 0.0) {  // the coat reflects its share; the rest is absorbed and transmitted
            float coatShare = coatSingle(ndv) + coatMulti(ndv);
            if (rnd() < coatShare) {
                d = rnd() < coatMulti(ndv) / max(coatShare, 1e-5)
                    ? sampleCosineHemisphere(n, rnd(), rnd())
                    : glossyDir(reflect(d, n), n, coatRough, 0.0, 0.0);
                continue;
            }
            thr *= coatThrough(ndv);
        }
#endif
        if (obj && rnd() < trans) {
            // Transmission: reflect or refract by Fresnel. Inside, the ray bounces until it can get
            // out (total internal reflection), tinted by the distance it travels. A thin wall lets
            // the light through unbent, tinted at each wall.
            if (rnd() < dielectricFresnel(ndv)) {
                thr *= specTint;
                d = glossyDir(reflect(d, n), n, rgh, specAniso, specRotation);
            } else if (thinWall == 1) {
                thr *= sqrt(thinTint());
                o = pos - n * SURFACE_BIAS;
            } else {
                vec3 microN = sampleGgxVndf(n, -d, rgh, 0.0, 0.0, rnd(), rnd());
                vec3 rd = refract(d, microN, 1.0 / ior);
                if (dot(rd, n) >= 0.0) rd = refract(d, n, 1.0 / ior);
                vec3 p = pos - n * 0.005;
                for (int k = 0; k < 6; k++) {
                    Hit hi = objectsHit(p, rd, 1e3, false, false, 0, true);
                    if (hi.kind == 0) break;  // no surface ahead (a mesh with holes): leave as is
                    p += rd * hi.t;
                    thr *= glassTint(hi.t);
                    vec3 nOut = hi.n;
                    vec3 exitN = -nOut;
                    vec3 exitMicro = sampleGgxVndf(exitN, -rd, rgh, 0.0, 0.0, rnd(), rnd());
                    vec3 outD = refract(rd, exitMicro, ior);
                    if (dot(outD, nOut) <= 0.0) outD = refract(rd, exitN, ior);
                    if (dot(outD, outD) == 0.0 || rnd() < dielectricFresnel(dot(outD, nOut))) {
                        rd = reflect(rd, -nOut);  // stays inside
                        p -= nOut * 0.005;
                        continue;
                    }
                    rd = outD;
                    p += nOut * 0.01;
                    break;
                }
                d = rd;
                o = p;
            }
        } else {
            // Opaque: a mirror bounce for the reflected share, otherwise diffuse (colour bleeding).
            float pm = clamp((refl.r + refl.g + refl.b) / 3.0, 0.0, 1.0);
            if (rnd() < pm) {
                thr *= refl / pm;  // tinted for metals
                vec3 ms = obj ? baseMultiEnvironment(ndv, rgh) : vec3(0.0);
                float pms = clamp(dot(ms, vec3(0.2126, 0.7152, 0.0722)) / pm, 0.0, 1.0);
                d = rnd() < pms ? sampleCosineHemisphere(n, rnd(), rnd())
                                : glossyDir(reflect(d, n), n, rgh,
                                            obj ? specAniso : 0.0,
                                            obj ? specRotation : 0.0);
            } else {
                specular = false;
                thr *= (obj ? (1.0 - metal) / (1.0 - trans) : 1.0) * (1.0 - refl) / (1.0 - pm);
                // subsurface: the walk gives the colour (toon: lightSurface already gave the light
                // under the camera's surface)
                if (obj && !toonHit && rnd() < sss) {
                    vec3 nOut;
                    o = pos;
                    if (!randomWalk(o, n, alb, thr, nOut)) break;
                    vec3 exitLight = vec3(0.0);  // light entering where the walk comes out
                    for (int i = 0; i < 4; i++) {
                        if (dot(lcol[i], lcol[i]) <= 0.0) continue;
                        vec3 Ld = coneDir(ldir[i], lsize[i]);
                        float ndl = dot(nOut, Ld);
                        if (ndl > 0.0) exitLight += lcol[i] * ndl * visible(o, Ld);
                    }
                    rad += thr * exitLight;
                    d = cosineDir(nOut);
                } else {
                    thr *= alb;
                    d = cosineDir(n);
                }
            }
        }
        if (b >= 1) {     // Russian roulette: stop dim paths early without biasing the average
            float keep = max(thr.r, max(thr.g, thr.b));
            if (rnd() > keep) break;
            thr /= keep;
        }
    }
    return mix(min(rad, vec3(fireClamp)), skyHor, fade0);  // clamp rare fireflies, then distant ground haze
}

void main() {
    vec2 fc = gl_FragCoord.xy - origin;
    seed = (uint(fc.x) * 1973u + uint(fc.y) * 9277u + uint(frameNo) * 26699u) | 1u;
    vec3 acc = vec3(0.0);
    for (int s = 0; s < spp; s++)
        acc += tracePath(floor(fc) + vec2(rnd(), rnd()));  // jitter inside the pixel = anti-aliasing
    outColor = vec4(acc, float(spp));
}
