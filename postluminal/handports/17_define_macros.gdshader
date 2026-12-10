shader_type canvas_item;
#define PI 3.14159265
#define POINTS 5.0
#define INNER 2.5
#define ROT(a) mat2(vec2(cos(a), -sin(a)), vec2(sin(a), cos(a)))
#define SAT(x) clamp((x), 0.0, 1.0)

float sdStar(vec2 p, float r, float n, float m) {
    float an = PI / n;
    float en = PI / m;
    vec2 acs = vec2(cos(an), sin(an));
    vec2 ecs = vec2(cos(en), sin(en));
    float bn = mod(atan(p.x, p.y), 2.0 * an) - an;
    p = length(p) * vec2(cos(bn), abs(sin(bn)));
    p -= r * acs;
    p += ecs * clamp(-dot(p, ecs), 0.0, r * acs.y / ecs.y);
    return length(p) * sign(p.x);
}
void fragment() {
    vec2 res = 1.0 / SCREEN_PIXEL_SIZE;
    vec2 fragCoord = vec2(FRAGCOORD.x, res.y - FRAGCOORD.y);
    vec2 p = (fragCoord - 0.5 * res) / res.y;
    p = ROT(TIME * 0.8) * p;
    float d = sdStar(p, 0.3, POINTS, INNER);
    float fill = SAT(0.5 - d / 0.008);
    vec3 col = vec3(0.1, 0.08, 0.15) + 0.15 * SAT(1.0 - abs(d) * 6.0) * vec3(0.4, 0.6, 1.0);
    col = mix(col, vec3(1.0, 0.85, 0.3) * (1.0 - 1.5 * SAT(-d)), fill);
    COLOR = vec4(col, 1.0);
}
