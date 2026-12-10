void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    int x = int(fragCoord.x) + int(iTime * 40.0);
    int y = int(fragCoord.y);
    int v = (x ^ y) & 255;
    int w = (x & y) & 255;
    int u = (x ^ (y * 2)) & 255;
    fragColor = vec4(float(v) / 255.0, float(u) / 255.0 * 0.6, float(w) / 255.0, 1.0);
}
