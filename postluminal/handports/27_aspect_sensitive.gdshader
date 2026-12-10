shader_type canvas_item;
void fragment() {
    vec2 res = 1.0 / SCREEN_PIXEL_SIZE;
    vec2 fragCoord = vec2(FRAGCOORD.x, res.y - FRAGCOORD.y);
    float aspect = res.x / res.y;
    vec2 uv = fragCoord / res;
    vec2 p = (uv - 0.5) * vec2(aspect, 1.0) * 2.0;
    float r = 0.6 + 0.1 * sin(TIME * 1.5);
    float d = length(p) - r;
    float fill = 1.0 - smoothstep(-0.01, 0.01, d);
    vec3 col = vec3(0.08, 0.1, 0.16) * (0.7 + 0.3 * cos(length(p) * 20.0 - TIME));
    col = mix(col, mix(vec3(0.95, 0.4, 0.3), vec3(0.95, 0.85, 0.4), 0.5 + 0.5 * p.y / r), fill);
    COLOR = vec4(col, 1.0);
}
