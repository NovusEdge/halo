float barFill(int i, vec2 p, float t) {
    if (abs(fract(p.x * 8.0) - 0.5) > 0.35) return 0.0;
    float h = 0.15 + 0.7 * (0.5 + 0.5 * sin(t * 1.5 + float(i) * 0.9));
    if (p.y > h) return 0.0;
    if (fract(p.y * 16.0) < 0.25) return 0.0;
    return 1.0;
}
vec3 barColor(int i, float y) {
    if (i == 0) return vec3(0.9, 0.3, 0.3);
    if (y > 0.6) return vec3(1.0, 0.9, 0.3);
    return 0.5 + 0.5 * cos(float(i) * 0.8 + vec3(0.0, 2.0, 4.0));
}
void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 p = fragCoord / iResolution.xy;
    int i = clamp(int(floor(p.x * 8.0)), 0, 7);
    float on = barFill(i, p, iTime);
    vec3 col = mix(vec3(0.06, 0.07, 0.1), barColor(i, p.y), on);
    fragColor = vec4(col, 1.0);
}
