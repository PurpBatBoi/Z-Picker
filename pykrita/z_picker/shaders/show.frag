// Shows the accumulated path-traced image: average, denoise, tone mapping, sRGB, dither
// (appended to color.glsl).
out vec4 outColor;
uniform sampler2D accum;  // rgb = summed radiance, a = sample count
uniform sampler2D gbuf;   // xyz = normal, w = camera distance (gbuffer.frag)
uniform vec2 origin;
uniform float denoise;    // 0 = off .. 1 = strongest

vec3 average(ivec2 p) { vec4 a = texelFetch(accum, p, 0); return a.rgb / max(a.a, 1.0); }

// Edge-preserving (cross-bilateral) filter: averages neighbours that lie on the same surface (similar
// normal and distance) and have similar colour. The colour tolerance shrinks as samples add up, so the
// filter fades out as the image converges and only smooths what is still noise.
vec3 denoised(ivec2 p) {
    vec3 c0 = average(p);
    vec4 g0 = texelFetch(gbuf, p, 0);
    float spp = max(texelFetch(accum, p, 0).a, 1.0);
    float tol = denoise * 0.5 / sqrt(spp);  // colour tolerance, in sqrt (perceptual-ish) space
    if (tol <= 0.0) return c0;
    ivec2 size = textureSize(accum, 0);
    bool sky0 = g0.w > 1e3;
    vec3 sum = vec3(0.0);
    float wsum = 0.0;
    for (int dy = -4; dy <= 4; dy++)
        for (int dx = -4; dx <= 4; dx++) {
            ivec2 q = clamp(p + ivec2(dx, dy), ivec2(0), size - 1);
            vec4 g = texelFetch(gbuf, q, 0);
            vec3 c = average(q);
            float w = exp(-float(dx * dx + dy * dy) / 18.0);  // spatial: sigma 3 pixels
            if (sky0 || g.w > 1e3) {
                w *= (sky0 && g.w > 1e3) ? 1.0 : 0.0;          // sky only blends with sky
            } else {
                w *= pow(max(dot(g.xyz, g0.xyz), 0.0), 32.0);   // same surface orientation
                w *= exp(-abs(g.w - g0.w) / (0.01 * g0.w));      // same depth (1% of the distance)
            }
            vec3 dc = sqrt(c) - sqrt(c0);
            w *= exp(-dot(dc, dc) / (tol * tol));
            sum += c * w;
            wsum += w;
        }
    return sum / wsum;  // the centre pixel always has weight 1
}

void main() {
    vec2 fc = gl_FragCoord.xy - origin;
    vec3 col = toDisplay(denoised(ivec2(fc)));
    float dither = (fract(sin(dot(fc, vec2(12.9898, 78.233))) * 43758.5453)
                  + fract(sin(dot(fc, vec2(39.3468, 11.1353))) * 24634.6345) - 1.0) / 255.0;
    outColor = vec4(toSrgb(col) + dither, 1.0);
}
