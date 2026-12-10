void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    ivec2 cell = ivec2(fragCoord) / 16;
    int checker = (cell.x + cell.y + int(iTime * 2.0)) % 2;
    float v = float(checker) * 0.8 + 0.1;
    fragColor = vec4(v, v * 0.5, 1.0 - v, 1.0);
}
