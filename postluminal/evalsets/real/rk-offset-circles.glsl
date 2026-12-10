// MIT - Robert Kossessa - https://github.com/Robert-K/ShaderEditor-examples/blob/daa9a2b87e124aa958d7b0d82a6f48aefdd9b1e0/Shaders/Offset%20Circles.glsl
#define PI 3.14159

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
	vec2 uv = fragCoord.xy / iResolution.xy;
  vec2 muv = uv;
  muv.y /= iResolution.xy.x/iResolution.xy.y;

  float count = 10.0;
  float tunnel = iTime * 0.9;
  float zoom = 0.5;
  float rot = iTime * 2.0;

  vec2 c = vec2(0.5);
  c.y /= iResolution.xy.x/iResolution.xy.y;

	vec2 d = muv - c;

  float l = length(d) / zoom - tunnel;

  float cir = sin(l*50.0);

  cir = step(cir,0.0);

  float a = sin(atan(d.x,d.y) * 0.5 * count + rot);

  a = step(a,0.0);

  vec3 col = vec3(1.0);
  col *= ((a-0.5)*2.0 * (cir-0.5)*2.0);

	fragColor = vec4(col, 1.0);
}
