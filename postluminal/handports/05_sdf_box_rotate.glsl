mat2 rot(float a) {
    float c = cos(a), s = sin(a);
    return mat2(c, -s, s, c);
}
float sdBox(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b;
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
}
void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 p = (fragCoord - 0.5 * iResolution.xy) / iResolution.y;
    p = rot(iTime) * p;
    float d = sdBox(p, vec2(0.18, 0.07), 0.05);
    float fill = 1.0 - smoothstep(-0.004, 0.004, d);
    vec3 col = vec3(0.1, 0.12, 0.2) * (0.6 + 0.4 * cos(d * 60.0));
    col = mix(col, vec3(0.95, 0.55, 0.25) * (1.0 - 2.0 * abs(d)), fill);
    fragColor = vec4(col, 1.0);
}
