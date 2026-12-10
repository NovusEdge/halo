shader_type canvas_item;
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
    float a = hash(i);
    float b = hash(i + ivec2(1, 0));
    float c = hash(i + ivec2(0, 1));
    float d = hash(i + ivec2(1, 1));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
void fragment() {
    vec2 res = 1.0 / SCREEN_PIXEL_SIZE;
    vec2 fragCoord = vec2(FRAGCOORD.x, res.y - FRAGCOORD.y);
    vec2 uv = fragCoord / res.y;
    float n = noise(uv * 8.0 + vec2(TIME * 0.7, TIME * 0.3));
    vec3 col = mix(vec3(0.1, 0.15, 0.4), vec3(0.95, 0.8, 0.5), n);
    COLOR = vec4(col, 1.0);
}
