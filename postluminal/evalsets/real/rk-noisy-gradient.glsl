// MIT - Robert Kossessa - https://github.com/Robert-K/ShaderEditor-examples/blob/daa9a2b87e124aa958d7b0d82a6f48aefdd9b1e0/Shaders/Noisy%20Gradient.glsl
float frac(float c) {
	return c - floor(c);
}

float rand(vec2 co) {
	return frac(sin(dot(co.yx+1.0,vec2(17.8509,75.7137)))*(43674.894+iTime/50.0));
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
	vec2 uv = fragCoord.xy / iResolution.xy;

  float m = step(uv.y,rand(uv));

	fragColor = vec4(vec3(m), 1.0);
}
