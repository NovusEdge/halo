shader_type canvas_item;
vec3 palette(float t, vec3 a, vec3 b, vec3 c, vec3 d) {
    return a + b * cos(6.28318 * (c * t + d));
}
void fragment() {
    vec2 res = 1.0 / SCREEN_PIXEL_SIZE;
    vec2 fragCoord = vec2(FRAGCOORD.x, res.y - FRAGCOORD.y);
    vec2 uv = fragCoord / res;
    float t = uv.x + 0.3 * uv.y - TIME * 0.2;
    float banded = floor(t * 8.0) / 8.0;
    vec3 col = palette(banded, vec3(0.5), vec3(0.5), vec3(1.0, 1.0, 0.5), vec3(0.8, 0.9, 0.3));
    col *= 0.8 + 0.2 * sin(fract(t * 8.0) * 3.14159);
    COLOR = vec4(col, 1.0);
}
