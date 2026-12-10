shader_type canvas_item;
const int OCTAVES = 5;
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
    vec2 uv = fragCoord / res.y;
    float c = fbm(uv * 3.0 + vec2(TIME * 0.3, TIME * 0.05));
    float cloud = smoothstep(0.4, 0.8, c);
    vec3 sky = mix(vec3(0.2, 0.4, 0.8), vec3(0.6, 0.75, 0.95), 1.0 - uv.y);
    vec3 col = mix(sky, vec3(1.0), cloud);
    COLOR = vec4(col, 1.0);
}
