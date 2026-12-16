// Guide image for the GI denoiser (appended to scene.glsl): surface normal and camera distance of the
// centre of each pixel. The sky gets distance 1e4 and no normal.
void main() {
    vec2 frag = gl_FragCoord.xy - origin;
    vec3 d = cameraRay(frag);
    Hit h = traceScene(camPos, d, false);
    outColor = h.kind == 0 ? vec4(0.0, 0.0, 0.0, 1e4) : vec4(h.n, h.t);
}
