// Guide image for the GI denoiser (appended to scene.glsl): surface normal and camera distance of the
// centre of each pixel. The sky gets distance 1e4 and no normal.
void main() {
    vec2 frag = gl_FragCoord.xy - origin;
    vec2 uv = frag / res * 2.0 - 1.0;
    vec3 d = normalize(camFwd + camRight * (uv.x * res.x / res.y * tanHalf) + camUp * (uv.y * tanHalf));
    Hit h = traceScene(camPos, d, false);
    outColor = h.kind == 0 ? vec4(0.0, 0.0, 0.0, 1e4) : vec4(h.n, h.t);
}
