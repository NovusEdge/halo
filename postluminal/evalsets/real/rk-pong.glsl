// MIT - Robert Kossessa - https://github.com/Robert-K/ShaderEditor-examples/blob/daa9a2b87e124aa958d7b0d82a6f48aefdd9b1e0/Shaders/Pong.glsl
float frac(float c) {
	return c - floor(c);
}

float lerp(float a, float b, float t) {
	return a + (b-a) * t;
}

float pingpong(float t) {
	return abs(frac(t)-0.5)*2.0;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
	vec2 uv = fragCoord.xy / iResolution.xy;
	float as = iResolution.xy.y / iResolution.xy.x;
  uv.y*= as;

 float t = iTime*0.5;

 vec2 pos = vec2(pingpong(t*1.31)*0.8+0.1,pingpong(t)*as*0.8+0.1*as);

 vec3 a;

 a += step(0.95*as, uv.y) * step(abs(uv.x-lerp(pingpong(ceil(t-1.0)*1.31),pingpong(ceil(t)*1.31),frac(t))*0.6-0.2),0.2);

 a += step(uv.y,0.05*as) * step(abs(uv.x-lerp(pingpong(ceil(t+0.5)*1.31),pingpong(ceil(t+1.5)*1.31),frac(t+0.5))*0.6-0.2),0.2);

 a += vec3(1.0,0.0,0.0) * step(length(uv-pos),0.1);
 //a += max(0.0,1.9-10.0*length(pos-uv));

	fragColor = vec4(a, 1.0);
}
