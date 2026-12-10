shader_type canvas_item;
float map(vec3 p) {
    return min(length(p) - 1.0, p.y + 1.0);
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
    vec3 ro = vec3(0.0, 0.6, -4.0);
    vec3 rd = normalize(vec3(p, 1.6));
    float t = 0.0;
    bool hit = false;
    for (int i = 0; i < 64; i++) {
        float d = map(ro + rd * t);
        if (d < 0.001) { hit = true; break; }
        t += d;
        if (t > 20.0) break;
    }
    vec3 col = mix(vec3(0.05, 0.06, 0.12), vec3(0.15, 0.2, 0.35), fragCoord.y / res.y);
    if (hit) {
        vec3 pos = ro + rd * t;
        vec3 n = calcNormal(pos);
        vec3 lightPos = vec3(3.0 * cos(TIME), 2.5, 3.0 * sin(TIME) - 1.0);
        vec3 l = normalize(lightPos - pos);
        float diff = max(dot(n, l), 0.0);
        vec3 base = pos.y < -0.99 ? vec3(0.5, 0.55, 0.5) : vec3(0.9, 0.4, 0.3);
        col = base * (0.1 + 0.9 * diff);
    }
    COLOR = vec4(col, 1.0);
}
