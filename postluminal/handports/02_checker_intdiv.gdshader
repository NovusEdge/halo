shader_type canvas_item;
void fragment() {
    vec2 res = 1.0 / SCREEN_PIXEL_SIZE;
    vec2 fragCoord = vec2(FRAGCOORD.x, res.y - FRAGCOORD.y);
    ivec2 cell = ivec2(fragCoord) / 16;
    int checker = (cell.x + cell.y + int(TIME * 2.0)) % 2;
    float v = float(checker) * 0.8 + 0.1;
    COLOR = vec4(v, v * 0.5, 1.0 - v, 1.0);
}
