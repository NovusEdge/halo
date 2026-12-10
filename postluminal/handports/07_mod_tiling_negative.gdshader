shader_type canvas_item;
void fragment() {
    vec2 res = 1.0 / SCREEN_PIXEL_SIZE;
    vec2 fragCoord = vec2(FRAGCOORD.x, res.y - FRAGCOORD.y);
    vec2 p = (fragCoord - 0.5 * res) / res.y;
    p += TIME * vec2(0.1, 0.07);
    vec2 cell = mod(p, 0.2) - 0.1;
    vec2 id = floor(p / 0.2);
    float dotMask = 1.0 - smoothstep(0.04, 0.05, length(cell));
    vec3 dotCol = 0.5 + 0.5 * cos(id.x * 1.3 + id.y * 2.1 + vec3(0.0, 2.0, 4.0));
    vec3 col = mix(vec3(0.06, 0.06, 0.1), dotCol, dotMask);
    COLOR = vec4(col, 1.0);
}
