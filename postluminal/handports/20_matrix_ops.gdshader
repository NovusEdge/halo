shader_type canvas_item;
mat3 rotX(float a) {
    float c = cos(a), s = sin(a);
    return mat3(vec3(1.0, 0.0, 0.0), vec3(0.0, c, s), vec3(0.0, -s, c));
}
mat3 rotY(float a) {
    float c = cos(a), s = sin(a);
    return mat3(vec3(c, 0.0, -s), vec3(0.0, 1.0, 0.0), vec3(s, 0.0, c));
}
float segDist(vec2 p, vec2 a, vec2 b) {
    vec2 pa = p - a;
    vec2 ba = b - a;
    float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h);
}
vec3 corner(int i) {
    return vec3(float(i & 1), float((i >> 1) & 1), float((i >> 2) & 1)) * 2.0 - 1.0;
}
void fragment() {
    vec2 res = 1.0 / SCREEN_PIXEL_SIZE;
    vec2 fragCoord = vec2(FRAGCOORD.x, res.y - FRAGCOORD.y);
    vec2 p = (fragCoord - 0.5 * res) / res.y;
    mat3 scale = mat3(vec3(1.0, 0.0, 0.0), vec3(0.0, 0.8, 0.0), vec3(0.0, 0.0, 0.6));
    mat3 m = rotY(TIME) * rotX(TIME * 0.7) * scale;
    mat3 nm = transpose(inverse(m));
    vec3 col = vec3(0.04, 0.05, 0.08);
    for (int i = 0; i < 8; i++) {
        for (int b = 0; b < 3; b++) {
            int j = i ^ (1 << b);
            if (j > i) {
                vec3 va = m * corner(i);
                vec3 vb = m * corner(j);
                vec2 a = va.xy / (va.z + 3.0) * 1.2;
                vec2 c = vb.xy / (vb.z + 3.0) * 1.2;
                float line = 1.0 - smoothstep(0.004, 0.012, segDist(p, a, c));
                vec3 axis = vec3(float(b == 0), float(b == 1), float(b == 2));
                float facing = abs(normalize(nm * axis).z);
                col += line * (0.3 + 0.7 * facing) * (0.5 + 0.5 * cos(float(b) * 2.0 + vec3(0.0, 2.0, 4.0)));
            }
        }
    }
    COLOR = vec4(col, 1.0);
}
