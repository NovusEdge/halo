float gPulse;
void updatePulse(float t) {
    gPulse = 0.5 + 0.5 * sin(t * 2.0);
}
float ring(vec2 p, float r) {
    return 1.0 - smoothstep(0.0, 0.015 + 0.02 * gPulse, abs(length(p) - r));
}
void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    updatePulse(iTime);
    vec2 p = (fragCoord - 0.5 * iResolution.xy) / iResolution.y;
    vec3 col = vec3(0.04, 0.05, 0.09);
    for (int i = 0; i < 4; i++) {
        float r = 0.08 + 0.07 * float(i) + 0.05 * gPulse;
        col += (0.5 + 0.5 * cos(float(i) * 1.5 + vec3(0.0, 2.0, 4.0))) * ring(p, r);
    }
    fragColor = vec4(col, 1.0);
}
