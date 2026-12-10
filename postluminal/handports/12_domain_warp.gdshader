shader_type canvas_item;
const int OCTAVES = 4;
uint hashBits(uvec2 v) {
    uint h = v.x * 374761393u + v.y * 668265263u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}
float hash(ivec2 i) {
    return float(hashBits(uvec2(i)) & 65535u) / 65535.0;
}
float noise(vec2 p) {
    ivec2 i = ivec2(floor(p));
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + ivec2(1, 0)), f.x), mix(hash(i + ivec2(0, 1)), hash(i + ivec2(1, 1)), f.x), f.y);
}
float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < OCTAVES; i++) {
        v += a * noise(p);
        p = p * 2.0 + vec2(3.7, 1.9);
        a *= 0.5;
    }
    return v;
}
void fragment() {
    vec2 res = 1.0 / SCREEN_PIXEL_SIZE;
    vec2 fragCoord = vec2(FRAGCOORD.x, res.y - FRAGCOORD.y);
    vec2 uv = fragCoord / res.y * 3.0;
    float t = TIME * 0.25;
    vec2 q = vec2(fbm(uv + vec2(0.0, t)), fbm(uv + vec2(5.2, 1.3) - t));
    float f = fbm(uv + 4.0 * q + vec2(t, 0.0));
    vec3 col = mix(vec3(0.1, 0.1, 0.35), vec3(0.9, 0.55, 0.3), f);
    col = mix(col, vec3(0.05, 0.4, 0.5), clamp(length(q) - 0.5, 0.0, 1.0));
    COLOR = vec4(col, 1.0);
}
