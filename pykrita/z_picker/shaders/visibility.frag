// The visibility pass (see visibility.vert): the nearest triangle at each camera sample, as
// 1 + triangle * NOBJ + object; the buffer is cleared to 0 = no shape (scene.glsl: cameraHit).
out vec4 outColor;
uniform int obj;
void main() { outColor = vec4(float(1 + gl_PrimitiveID * NOBJ + obj)); }
