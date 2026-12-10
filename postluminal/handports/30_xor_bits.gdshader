shader_type canvas_item;
void fragment() {
    vec2 res = 1.0 / SCREEN_PIXEL_SIZE;
    vec2 fragCoord = vec2(FRAGCOORD.x, res.y - FRAGCOORD.y);
    int x = int(fragCoord.x) + int(TIME * 40.0);
    int y = int(fragCoord.y);
    int v = (x ^ y) & 255;
    int w = (x & y) & 255;
    int u = (x ^ (y * 2)) & 255;
    COLOR = vec4(float(v) / 255.0, float(u) / 255.0 * 0.6, float(w) / 255.0, 1.0);
}
