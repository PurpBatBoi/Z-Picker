// The visibility pass: rasterizes the full mesh of one object (objPlace, yaw) with the camera the ray
// tracer uses, so each covered camera sample learns which triangle it sees (visibility.frag). gpu.py
// prepends the #version line and the defines of TEX_W and TEX_SHIFT and draws 3 vertices per triangle,
// without vertex buffers: each vertex reads its corner from meshTris (layout: see scene.glsl).
uniform sampler2D meshTris;
uniform float yaw;
uniform vec4 objPlace;  // the object's objs[] entry: centre, scale
uniform vec3 camPos, camFwd, camRight, camUp;
uniform float tanHalf;
uniform vec2 res;
const float NEAR = 0.05, FAR = 200.0;  // depth range: the scene lies well inside it
vec4 texel(int i) { return texelFetch(meshTris, ivec2(i & (TEX_W - 1), i >> TEX_SHIFT), 0); }
void main() {
    int tri = gl_VertexID / 3, corner = gl_VertexID - 3 * tri;
    vec3 v = texel(3 * tri).xyz;
    if (corner > 0) v += texel(3 * tri + corner).xyz;
    float c = cos(yaw), s = sin(yaw);
    vec3 rel = objPlace.xyz + objPlace.w * vec3(c * v.x - s * v.z, v.y, s * v.x + c * v.z) - camPos;
    float z = dot(rel, camFwd);
    // the inverse of shadePixel's camera ray: x / z and y / z scaled to -1..1 across the preview
    gl_Position = vec4(dot(rel, camRight) / (res.x / res.y * tanHalf), dot(rel, camUp) / tanHalf,
                       (z * (FAR + NEAR) - 2.0 * FAR * NEAR) / (FAR - NEAR), z);
}
