// Entry point of the real-time renderer (appended to scene.glsl).
void main() {
    vec2 fc = gl_FragCoord.xy - origin;  // pixel inside the preview
    // +-1/255 triangular dither hides 8-bit banding in smooth gradients
    vec2 q = fc;
    float dither = (fract(sin(dot(q, vec2(12.9898, 78.233))) * 43758.5453)
                  + fract(sin(dot(q, vec2(39.3468, 11.1353))) * 24634.6345) - 1.0) / 255.0;
    // aaGrid x aaGrid samples (1 = the pixel centre), averaged in display space so edges blend the way
    // they look. One call site: the compiler copies all of shadePixel into every place that calls it.
    vec3 acc = vec3(0.0);
    for (int i = 0; i < aaGrid; i++)
        for (int j = 0; j < aaGrid; j++)
            acc += toSrgb(shadePixel(fc + (vec2(i, j) + 0.5) / float(aaGrid) - 0.5));
    outColor = vec4(acc / float(aaGrid * aaGrid) + dither, 1.0);
}
