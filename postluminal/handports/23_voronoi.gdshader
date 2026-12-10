shader_type canvas_item;
uint ihash(uint x) {
    x = (x ^ (x >> 16u)) * 2146121005u;
    x = (x ^ (x >> 15u)) * 2221713035u;
    return x ^ (x >> 16u);
}
uint cellHash(ivec2 c) {
    return ihash(uint(c.x) * 1597334673u + ihash(uint(c.y)));
}
void fragment() {
    vec2 res = 1.0 / SCREEN_PIXEL_SIZE;
    vec2 fragCoord = vec2(FRAGCOORD.x, res.y - FRAGCOORD.y);
    vec2 p = fragCoord / res.y * 5.0 + 4.0;
    ivec2 ic = ivec2(floor(p));
    vec2 f = fract(p);
    float best = 8.0;
    ivec2 bestCell = ic;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            ivec2 g = ivec2(i, j);
            uint h = cellHash(ic + g);
            vec2 o = vec2(float(h & 1023u), float((h >> 10u) & 1023u)) / 1023.0;
            o = 0.5 + 0.5 * sin(TIME * 0.8 + 6.2831853 * o);
            vec2 r = vec2(g) + o - f;
            float d = dot(r, r);
            if (d < best) {
                best = d;
                bestCell = ic + g;
            }
        }
    }
    float dist = sqrt(best);
    float tint = float(cellHash(bestCell) & 255u) / 255.0;
    vec3 col = (0.5 + 0.5 * cos(tint * 6.2831853 + vec3(0.0, 2.0, 4.0))) * (0.55 + 0.45 * smoothstep(0.0, 0.5, dist));
    col = mix(col, vec3(1.0), 1.0 - smoothstep(0.03, 0.06, dist));
    COLOR = vec4(col, 1.0);
}
