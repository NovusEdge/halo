void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = fragCoord / iResolution.xy;
    float exposure = 0.6 + 0.4 * sin(iTime);
    vec3 hdr = vec3(4.0 * uv.x, 2.0 * uv.y + 0.5 * uv.x, 3.0 * (1.0 - uv.x) * uv.y) * exposure * 1.5;
    vec3 mapped = hdr / (1.0 + hdr);
    vec3 col = pow(clamp(mapped, 0.0, 1.0), vec3(1.0 / 2.2));
    fragColor = vec4(col, 1.0);
}
