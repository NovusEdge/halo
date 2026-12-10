// MIT - Robert Kossessa - https://github.com/Robert-K/ShaderEditor-examples/blob/daa9a2b87e124aa958d7b0d82a6f48aefdd9b1e0/Shaders/Bond%20Intro.glsl
#define BLOOD 5.

float frac(float c) {
	return c - floor(c);
}

float rand(vec2 co) {
	return frac(sin(dot(co.yx+1.0,vec2(17.8509,75.7137)))*43674.894);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
	vec2 uv = fragCoord.xy / iResolution.xy;
  uv.y /= iResolution.xy.x/iResolution.xy.y;

  vec2 d = uv-vec2(0.5,0.9);
  float v = step(0.9,sin(atan(d.x,d.y)*10.0+10.0*pow(length(d),0.5)));
  v = max(v, step(length(d),0.2));

  float a = 0.3;
  float r = 0.5;
  for(int i=0;i<10;i++) {
  	float x = (rand(vec2(i))*2.0-1.0)*50.0;
  	r += sin(uv.x*x+iTime);
  }
  r /= 10.0;
  float m = step((r*0.5+0.5)*a+0.5-a/2.0,uv.y-1.0+(iTime-BLOOD)/10.0);

	fragColor = vec4(v-m*(1.0-vec3(0.75,0.0,0.0)), 1.0);
}
