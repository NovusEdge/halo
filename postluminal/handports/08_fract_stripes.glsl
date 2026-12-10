void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = fragCoord / iResolution.y;
    float s = fract((uv.x + uv.y) * 6.0 - iTime * 0.5);
    float stripe = step(0.5, s);
    float shade = 0.7 + 0.3 * fract(s * 2.0);
    vec3 col = mix(vec3(0.95, 0.85, 0.3), vec3(0.15, 0.2, 0.5), stripe) * shade;
    fragColor = vec4(col, 1.0);
}
