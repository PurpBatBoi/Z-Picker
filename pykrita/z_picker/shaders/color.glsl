// Exposure, tone mapping and sRGB encoding, shared by the real-time renderer and the GI display
// so both show the same picture. Not a complete shader: gpu.py prepends the #version line.
uniform float expo;
uniform int toneMode;  // index into scene.TONEMAPS: 0 = soft roll-off, 1 = AgX, 2 = ACES

// Linear sRGB from the cube roots of OKLab's LMS cone responses (Bjorn Ottosson; gpu.py:
// _oklab_roots goes the other way). OKLab is linear in those roots, so colours mixed there mix in
// OKLab, which blends the way colour is seen: even steps of lightness, no muddy grey between
// opposite hues.
vec3 oklabRootsToLinear(vec3 r) {
    vec3 lms = r * r * r;
    return max(vec3(dot(lms, vec3(4.0767416621, -3.3077115913, 0.2309699292)),
                    dot(lms, vec3(-1.2684380046, 2.6097574011, -0.3413193965)),
                    dot(lms, vec3(-0.0041960863, -0.7034186147, 1.7076147010))), 0.0);
}

vec3 toSrgb(vec3 c) {
    c = clamp(c, 0.0, 1.0);
    return mix(1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, c * 12.92, lessThanEqual(c, vec3(0.0031308)));
}

// AgX (minimal version by Benjamin Wrensch): log encoding in a slightly desaturated space, then a
// sigmoid contrast curve. The curve's output is display-encoded (gamma 2.2), so it is linearised again.
vec3 agx(vec3 c) {
    const mat3 inset = mat3(0.842479062253094, 0.0423282422610123, 0.0423756549057051,
                            0.0784335999999992, 0.878468636469772, 0.0784336,
                            0.0792237451477643, 0.0791661274605434, 0.879142973793104);
    const mat3 outset = mat3(1.19687900512017, -0.0528968517574562, -0.0529716355144438,
                             -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
                             -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
    const float minEv = -12.47393, maxEv = 4.026069;
    vec3 x = (clamp(log2(max(inset * c, vec3(1e-10))), minEv, maxEv) - minEv) / (maxEv - minEv);
    vec3 x2 = x * x, x4 = x2 * x2;
    x = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
    return pow(clamp(outset * x, 0.0, 1.0), vec3(2.2));
}

// ACES filmic curve (Stephen Hill's fit of the RRT + ODT).
vec3 aces(vec3 c) {
    const mat3 toAces = mat3(0.59719, 0.07600, 0.02840, 0.35458, 0.90834, 0.13383, 0.04823, 0.01566, 0.83777);
    const mat3 fromAces = mat3(1.60475, -0.10208, -0.00327, -0.53108, 1.10813, -0.07276, -0.07367, -0.00605, 1.07602);
    vec3 v = toAces * c;
    v = (v * (v + 0.0245786) - 0.000090537) / (v * (0.983729 * v + 0.4329510) + 0.238081);
    return clamp(fromAces * v, 0.0, 1.0);
}

// Scene-referred linear colour -> display-referred linear colour (before sRGB encoding).
vec3 toDisplay(vec3 col) {
    col *= expo;
    if (toneMode == 1) return agx(col);
    if (toneMode == 2) return aces(col);
    return mix(col, 0.8 + 0.2 * tanh((col - 0.8) / 0.2), greaterThan(col, vec3(0.8)));
}
