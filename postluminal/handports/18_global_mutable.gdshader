shader_type canvas_item;
float pulse(float t) {
    return 0.5 + 0.5 * sin(t * 2.0);
}
float ring(vec2 p, float r, float pulse_value) {
    return 1.0 - smoothstep(0.0, 0.015 + 0.02 * pulse_value, abs(length(p) - r));
}
void fragment() {
    vec2 res = 1.0 / SCREEN_PIXEL_SIZE;
    vec2 fragCoord = vec2(FRAGCOORD.x, res.y - FRAGCOORD.y);
    float gPulse = pulse(TIME);
    vec2 p = (fragCoord - 0.5 * res) / res.y;
    vec3 col = vec3(0.04, 0.05, 0.09);
    for (int i = 0; i < 4; i++) {
        float r = 0.08 + 0.07 * float(i) + 0.05 * gPulse;
        col += (0.5 + 0.5 * cos(float(i) * 1.5 + vec3(0.0, 2.0, 4.0))) * ring(p, r, gPulse);
    }
    COLOR = vec4(col, 1.0);
}
