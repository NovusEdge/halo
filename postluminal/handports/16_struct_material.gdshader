shader_type canvas_item;
struct Material {
    vec3 color;
    vec3 rim;
    float shininess;
};
vec3 shade(Material m, float d, float radius) {
    float inside = 1.0 - smoothstep(-0.004, 0.004, d);
    float core = pow(max(1.0 + d / radius, 0.0), m.shininess);
    float rim = (1.0 - smoothstep(0.0, 0.03, abs(d))) * 0.5;
    return (m.color * (0.5 + 0.5 * core) + m.rim * rim) * inside;
}
void fragment() {
    vec2 res = 1.0 / SCREEN_PIXEL_SIZE;
    vec2 fragCoord = vec2(FRAGCOORD.x, res.y - FRAGCOORD.y);
    vec2 p = (fragCoord - 0.5 * res) / res.y;
    Material a = Material(vec3(0.9, 0.35, 0.3), vec3(1.0, 0.9, 0.5), 2.0);
    Material b = Material(vec3(0.25, 0.55, 0.9), vec3(0.6, 1.0, 1.0), 4.0);
    vec2 ca = vec2(-0.2 + 0.1 * sin(TIME), 0.05 * cos(TIME * 1.3));
    vec2 cb = vec2(0.25, -0.1 + 0.12 * sin(TIME * 0.8));
    float da = length(p - ca) - 0.2;
    vec2 q = abs(p - cb) - vec2(0.15, 0.1);
    float db = length(max(q, vec2(0.0))) + min(max(q.x, q.y), 0.0);
    vec3 col = vec3(0.07, 0.07, 0.1);
    col = max(col, shade(a, da, 0.2));
    col = max(col, shade(b, db, 0.15));
    COLOR = vec4(col, 1.0);
}
