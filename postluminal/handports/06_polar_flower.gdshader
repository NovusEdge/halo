shader_type canvas_item;
void fragment() {
    vec2 res = 1.0 / SCREEN_PIXEL_SIZE;
    vec2 fragCoord = vec2(FRAGCOORD.x, res.y - FRAGCOORD.y);
    vec2 p = (fragCoord - 0.5 * res) / res.y;
    float ang = atan(p.y, p.x);
    float r = length(p);
    float edge = 0.2 + 0.1 * cos(5.0 * ang + TIME * 1.5);
    float petal = 1.0 - smoothstep(0.0, 0.01, r - edge);
    float core = 1.0 - smoothstep(0.03, 0.05, r);
    vec3 col = vec3(0.05, 0.1, 0.15) + 0.1 * vec3(0.5 + 0.5 * sin(ang * 5.0 - TIME));
    col = mix(col, mix(vec3(1.0, 0.4, 0.6), vec3(1.0, 0.8, 0.3), r / 0.3), petal);
    col = mix(col, vec3(0.3, 0.15, 0.05), core);
    COLOR = vec4(col, 1.0);
}
