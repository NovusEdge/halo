shader_type canvas_item;
void fragment() {
    vec2 res = 1.0 / SCREEN_PIXEL_SIZE;
    vec2 fragCoord = vec2(FRAGCOORD.x, res.y - FRAGCOORD.y);
    vec2 uv = fragCoord / res.y;
    float s = fract((uv.x + uv.y) * 6.0 - TIME * 0.5);
    float stripe = step(0.5, s);
    float shade = 0.7 + 0.3 * fract(s * 2.0);
    vec3 col = mix(vec3(0.95, 0.85, 0.3), vec3(0.15, 0.2, 0.5), stripe) * shade;
    COLOR = vec4(col, 1.0);
}
