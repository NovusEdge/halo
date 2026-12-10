void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 p = fragCoord / iResolution.y * 8.0;
    float t = iTime;
    float v = sin(p.x + t);
    v += sin((p.y + t) * 0.5);
    v += sin((p.x + p.y + t) * 0.5);
    vec2 c = p + 0.5 * vec2(sin(t * 0.2), cos(t * 0.33)) * 4.0;
    v += sin(sqrt(c.x * c.x + c.y * c.y + 1.0) + t);
    v *= 0.5;
    vec3 col = 0.5 + 0.5 * vec3(sin(3.14159 * v), sin(3.14159 * v + 2.0944), sin(3.14159 * v + 4.1888));
    fragColor = vec4(col, 1.0);
}
