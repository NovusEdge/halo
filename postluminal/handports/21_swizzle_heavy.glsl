void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = fragCoord / iResolution.xy;
    vec3 c = vec3(uv, 0.5 + 0.5 * sin(iTime));
    vec3 w = c.zxy * c.yzx + c.bgr * 0.5;
    vec4 q = vec4(w.xy, w.zx).wzyx;
    float s = sin(10.0 * q.x + iTime) + sin(8.0 * q.y - iTime * 1.3) + sin(6.0 * (uv.x + uv.y) + iTime * 0.7);
    vec3 col = 0.5 + 0.5 * cos(s + vec3(0.0, 2.0, 4.0) + q.xyz * 3.0);
    col.rg = col.gr;
    col.xz *= vec2(1.0, 0.7);
    col = mix(col.bgr, col, 0.5 + 0.5 * sin(iTime * 0.5));
    fragColor = vec4(col, 1.0);
}
