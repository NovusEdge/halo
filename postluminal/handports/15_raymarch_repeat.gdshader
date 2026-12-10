shader_type canvas_item;
float map(vec3 p) {
    vec3 q = mod(p + 1.5, 3.0) - 1.5;
    return length(q) - 0.5;
}
vec3 calcNormal(vec3 p) {
    vec2 e = vec2(0.001, 0.0);
    return normalize(vec3(
        map(p + e.xyy) - map(p - e.xyy),
        map(p + e.yxy) - map(p - e.yxy),
        map(p + e.yyx) - map(p - e.yyx)));
}
void fragment() {
    vec2 res = 1.0 / SCREEN_PIXEL_SIZE;
    vec2 fragCoord = vec2(FRAGCOORD.x, res.y - FRAGCOORD.y);
    vec2 p = (fragCoord - 0.5 * res) / res.y;
    vec3 ro = vec3(1.0 + 0.3 * sin(TIME * 0.5), 1.0 + 0.3 * cos(TIME * 0.7), TIME * 1.5);
    vec3 rd = normalize(vec3(p, 1.0));
    float t = 0.0;
    bool hit = false;
    for (int i = 0; i < 80; i++) {
        float d = map(ro + rd * t);
        if (d < 0.001) { hit = true; break; }
        t += d;
        if (t > 30.0) break;
    }
    vec3 col = vec3(0.02, 0.03, 0.06);
    if (hit) {
        vec3 pos = ro + rd * t;
        vec3 n = calcNormal(pos);
        float diff = max(dot(n, normalize(vec3(0.5, 0.8, -0.6))), 0.0);
        vec3 base = 0.5 + 0.5 * cos(floor(pos / 3.0 + 0.5).x + floor(pos / 3.0 + 0.5).z + vec3(0.0, 2.0, 4.0));
        col = base * (0.15 + 0.85 * diff) * exp(-0.08 * t);
    }
    COLOR = vec4(col, 1.0);
}
