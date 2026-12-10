shader_type canvas_item;
uint ihash(uint x) {
    x = (x ^ (x >> 16u)) * 2146121005u;
    x = (x ^ (x >> 15u)) * 2221713035u;
    return x ^ (x >> 16u);
}
float starLayer(vec2 uv, float scale, float speed, float t, uint seed) {
    vec2 p = uv * scale + vec2(t * speed, 0.0);
    ivec2 ic = ivec2(floor(p));
    vec2 f = fract(p) - 0.5;
    uint h = ihash(uint(ic.x) + ihash(uint(ic.y) + seed));
    vec2 off = (vec2(float(h & 255u), float((h >> 8u) & 255u)) / 255.0 - 0.5) * 0.5;
    float brightness = float((h >> 16u) & 255u) / 255.0;
    float twinkle = 0.6 + 0.4 * sin(t * 3.0 + brightness * 6.2831853);
    float d = length(f - off);
    return (1.0 - smoothstep(0.0, 0.15, d)) * (0.3 + 0.7 * brightness) * twinkle;
}
void fragment() {
    vec2 res = 1.0 / SCREEN_PIXEL_SIZE;
    vec2 fragCoord = vec2(FRAGCOORD.x, res.y - FRAGCOORD.y);
    vec2 uv = fragCoord / res.y;
    vec3 col = mix(vec3(0.02, 0.02, 0.06), vec3(0.06, 0.04, 0.12), uv.y);
    for (int i = 0; i < 4; i++) {
        float layer = float(i);
        float s = starLayer(uv, 8.0 + 7.0 * layer, 0.15 + 0.2 * layer, TIME, uint(i) * 977u);
        col += s * (0.6 + 0.4 * cos(layer * 1.7 + vec3(0.0, 2.0, 4.0)));
    }
    COLOR = vec4(col, 1.0);
}
