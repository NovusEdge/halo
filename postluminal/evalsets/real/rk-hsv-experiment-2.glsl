// MIT - Robert Kossessa - https://github.com/Robert-K/ShaderEditor-examples/blob/daa9a2b87e124aa958d7b0d82a6f48aefdd9b1e0/Shaders/HSV%20Experiment%202.glsl
float frac(float c) {
	return c - floor(c);
}

float rand(vec2 co) {
	return frac(sin(dot(co.yx+1.0,vec2(17.8509,75.7137)))*43674.894);
}

vec3 hsv2rgb(vec3 c) {
  vec3 rgb = clamp(abs(mod(c.x*6.0+vec3(0.0,4.0,2.0),6.0)-3.0)-1.0, 0.0, 1.0 );
  rgb = rgb*rgb*(3.0-2.0*rgb);
  return c.z * mix( vec3(1.0), rgb, c.y);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
	vec2 uv = fragCoord.xy / iResolution.xy;

	float v = length(uv-vec2(0.5))*1.5;

	uv.y /= iResolution.xy.x / iResolution.xy.y;

 vec3 col= hsv2rgb(vec3(
 	0.03*iTime+rand(vec2(floor(uv.x*20.0),floor(20.0*uv.y+0.5*iTime))),
 	1.0,1.0));

  col.r += floor(uv.x*20.0)/20.0;

  col = hsv2rgb(col);

	fragColor = vec4(col-v, 1.0);
}
