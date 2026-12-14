// Prepares an HDRI for lighting (its own program; gpu.py prepends #version). Each output texel is
// the average of a stepX x stepY block of src: the image at a smaller size, or a blurred copy for ambient
// light. With rgbe == 1, src holds raw Radiance bytes (r, g, b mantissas and a shared exponent),
// decoded here. Results stay below the half-float maximum of the target.
out vec4 outColor;
uniform sampler2D src;
uniform int stepX, stepY;
uniform int rgbe;

void main() {
    ivec2 base = ivec2(gl_FragCoord.xy) * ivec2(stepX, stepY);
    vec3 sum = vec3(0.0);
    for (int y = 0; y < stepY; y++)
        for (int x = 0; x < stepX; x++) {
            vec4 t = texelFetch(src, base + ivec2(x, y), 0);
            if (rgbe == 1) {
                t = floor(t * 255.0 + 0.5);
                t.rgb = t.a > 0.0 ? (t.rgb + 0.5) * exp2(t.a - 136.0) : vec3(0.0);
            }
            sum += t.rgb;
        }
    outColor = vec4(min(sum / float(stepX * stepY), vec3(60000.0)), 1.0);
}
