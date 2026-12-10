shader_type canvas_item;
float smin(float a, float b, float k) {
    float h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}
void fragment() {
    vec2 res = 1.0 / SCREEN_PIXEL_SIZE;
    vec2 fragCoord = vec2(FRAGCOORD.x, res.y - FRAGCOORD.y);
    vec2 p = (fragCoord - 0.5 * res) / res.y;
    vec2 c1 = vec2(0.22 * cos(TIME * 0.9), 0.1 * sin(TIME * 1.3));
    vec2 c2 = -c1;
    float d1 = length(p - c1) - 0.13;
    float d2 = length(p - c2) - 0.1;
    float d = smin(d1, d2, 0.15);
    float fill = 1.0 - smoothstep(-0.004, 0.004, d);
    vec3 col = vec3(0.06, 0.07, 0.12) * (0.7 + 0.3 * cos(d * 90.0));
    col = mix(col, vec3(0.3, 0.9, 0.7) * (1.0 + 4.0 * d), fill);
    COLOR = vec4(col, 1.0);
}
