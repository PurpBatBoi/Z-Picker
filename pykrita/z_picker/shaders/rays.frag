// Entry point of the camera rays pass (appended to scene.glsl): surfaceRays for every camera sample,
// aaGrid x aaGrid texels per pixel, into three textures that the real-time renderer reads
// (cameraRays). They depend only on the geometry and the lights, so gpu.py draws this again only when
// those change, not for a new colour or material. Each draw is one batch of rays, its patterns turned
// by rayBatch. Batch 0, drawn at once, walks the simplified meshes; the batches after it, drawn while
// the preview is still, walk the full meshes, replace batch 0 and are averaged by gpu.py, so the soft
// shadows and occlusion lose their grain and follow every detail of the shapes.
uniform int rayBatch;
layout(location = 1) out vec4 outThick;
layout(location = 2) out vec4 outAo;
void main() {
    vec2 frag = gl_FragCoord.xy / float(aaGrid);  // the sample's position in pixels, as in fast.frag
    vec3 d = cameraRay(frag);
    float shift = fract(0.618034 * float(rayBatch));  // batches spread evenly (golden ratio)
    jitter += 6.2832 * shift;
    ringOffset = fract(0.5 + shift);
    Hit h = cameraHit(frag, d);
    float ao = 1.0;
    vec4 shadow = vec4(1.0), thick = vec4(2.0);
    if (h.kind > 0) surfaceRays(camPos + d * h.t, h.n, h.kind == 1, true, rayBatch > 0, CAMERA_RAYS, ao, shadow, thick);
    outColor = shadow;
    outThick = thick;
    outAo = vec4(ao);
}
