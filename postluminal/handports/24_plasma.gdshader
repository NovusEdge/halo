shader_type canvas_item;
void fragment() {
    vec2 res = 1.0 / SCREEN_PIXEL_SIZE;
    vec2 fragCoord = vec2(FRAGCOORD.x, res.y - FRAGCOORD.y);
    vec2 p = fragCoord / res.y * 8.0;
    float t = TIME;
    float v = sin(p.x + t);
    v += sin((p.y + t) * 0.5);
    v += sin((p.x + p.y + t) * 0.5);
    vec2 c = p + 0.5 * vec2(sin(t * 0.2), cos(t * 0.33)) * 4.0;
    v += sin(sqrt(c.x * c.x + c.y * c.y + 1.0) + t);
    v *= 0.5;
    vec3 col = 0.5 + 0.5 * vec3(sin(3.14159 * v), sin(3.14159 * v + 2.0944), sin(3.14159 * v + 4.1888));
    COLOR = vec4(col, 1.0);
}
