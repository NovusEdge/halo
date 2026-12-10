shader_type canvas_item;
void fragment() {
    vec2 res = 1.0 / SCREEN_PIXEL_SIZE;
    vec2 fragCoord = vec2(FRAGCOORD.x, res.y - FRAGCOORD.y);
    vec2 p = (fragCoord - 0.5 * res) / res.y;
    int n = 2 + int(floor(mod(TIME * 1.5, 8.0)));
    vec3 col = vec3(0.04, 0.05, 0.08);
    for (int i = 0; i < n; i++) {
        float a = 6.2831853 * float(i) / float(n) + TIME;
        vec2 c = 0.3 * vec2(cos(a), sin(a));
        float dotMask = 1.0 - smoothstep(0.03, 0.045, length(p - c));
        col += dotMask * (0.5 + 0.5 * cos(float(i) * 0.9 + vec3(0.0, 2.0, 4.0)));
    }
    COLOR = vec4(col, 1.0);
}
