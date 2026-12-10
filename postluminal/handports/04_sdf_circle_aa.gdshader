shader_type canvas_item;
void fragment() {
    vec2 res = 1.0 / SCREEN_PIXEL_SIZE;
    vec2 fragCoord = vec2(FRAGCOORD.x, res.y - FRAGCOORD.y);
    vec2 p = (fragCoord - 0.5 * res) / res.y;
    float r = 0.25 + 0.1 * sin(TIME * 2.0);
    float d = length(p) - r;
    float fill = 1.0 - smoothstep(-0.004, 0.004, d);
    float glow = 0.15 / (1.0 + 40.0 * max(d, 0.0));
    vec3 col = vec3(0.04, 0.05, 0.1) + glow * vec3(0.3, 0.5, 1.0);
    col = mix(col, vec3(1.0, 0.7, 0.2), fill);
    COLOR = vec4(col, 1.0);
}
