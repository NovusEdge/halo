shader_type canvas_item;
void fragment() {
    vec2 res = 1.0 / SCREEN_PIXEL_SIZE;
    vec2 fragCoord = vec2(FRAGCOORD.x, res.y - FRAGCOORD.y);
    vec2 uv = fragCoord / res;
    vec3 col = 0.5 + 0.5 * cos(TIME + uv.xyx + vec3(0.0, 2.0, 4.0));
    COLOR = vec4(col, 1.0);
}
