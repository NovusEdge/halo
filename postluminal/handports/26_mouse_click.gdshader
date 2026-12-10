shader_type canvas_item;
uniform vec4 iMouse;
void fragment() {
    vec2 res = 1.0 / SCREEN_PIXEL_SIZE;
    vec2 fragCoord = vec2(FRAGCOORD.x, res.y - FRAGCOORD.y);
    vec2 click = iMouse.z > 0.0 ? iMouse.zw : 0.5 * res;
    float r = length(fragCoord - click) / res.y;
    float wave = sin(r * 60.0 - TIME * 6.0) * exp(-r * 3.0);
    vec3 col = vec3(0.1, 0.15, 0.3) + wave * vec3(0.4, 0.5, 0.6);
    col += (1.0 - smoothstep(0.0, 0.012, r)) * vec3(1.0, 0.8, 0.4);
    COLOR = vec4(col, 1.0);
}
