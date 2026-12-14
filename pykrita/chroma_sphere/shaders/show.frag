#version 330 core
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
}
