void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float aspect = iResolution.x / iResolution.y;
    vec2 uv = fragCoord / iResolution.xy;
    vec2 p = (uv - 0.5) * vec2(aspect, 1.0) * 2.0;
    float r = 0.6 + 0.1 * sin(iTime * 1.5);
    float d = length(p) - r;
    float fill = 1.0 - smoothstep(-0.01, 0.01, d);
    vec3 col = vec3(0.08, 0.1, 0.16) * (0.7 + 0.3 * cos(length(p) * 20.0 - iTime));
    col = mix(col, mix(vec3(0.95, 0.4, 0.3), vec3(0.95, 0.85, 0.4), 0.5 + 0.5 * p.y / r), fill);
    fragColor = vec4(col, 1.0);
}
