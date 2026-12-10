shader_type canvas_item;
uniform vec4 iMouse;
const vec3 PALETTE[3] = { vec3(0.9, 0.3, 0.2), vec3(0.2, 0.7, 0.4), vec3(0.2, 0.4, 0.9) };
float ring(vec2 p, float r) { return 1.0 - smoothstep(0.0, 0.02, abs(length(p) - r)); }
void fragment() {
    vec2 res = 1.0 / SCREEN_PIXEL_SIZE;
    vec2 fragCoord = vec2(FRAGCOORD.x, res.y - FRAGCOORD.y);
    vec2 p = (fragCoord - 0.5 * res) / res.y;
    vec2 m = (iMouse.xy - 0.5 * res) / res.y;
    vec3 col = vec3(0.05);
    for (int i = 0; i < 3; i++) {
        float r = 0.15 + 0.1 * float(i) + 0.03 * sin(TIME * 1.7 + float(i));
        col += PALETTE[i] * ring(p - m, r);
    }
    COLOR = vec4(col, 1.0);
}
