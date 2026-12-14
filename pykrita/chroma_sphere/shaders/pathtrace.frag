// Path tracer entry point (appended to scene.glsl). Samples are added into a float buffer
// (additive blending); rgb = summed radiance, alpha = sample count. Used for "Global illumination".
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
