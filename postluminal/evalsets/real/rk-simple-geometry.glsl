// MIT - Robert Kossessa - https://github.com/Robert-K/ShaderEditor-examples/blob/daa9a2b87e124aa958d7b0d82a6f48aefdd9b1e0/Shaders/Simple%20Geometry.glsl
#define PI 3.14159

vec2 remap(vec2 coord) {
	if (iResolution.xy.x>iResolution.xy.y) {
		return coord / iResolution.xy * vec2(iResolution.xy.x/iResolution.xy.y,1.0);
	} else {
		return coord / iResolution.xy * vec2(1.0,iResolution.xy.y/iResolution.xy.x);
	}
}

float rect(vec2 uv, vec2 pos, vec2 size, float rot) {
	uv = (uv-pos) * mat2(cos(rot), sin(rot), -sin(rot), cos(rot));
	uv += pos;
 return (step(uv.x,pos.x+size.x/2.0) - step(uv.x,pos.x-size.x/2.0)) * (step(uv.y,pos.y+size.y/2.0) - step(uv.y,pos.y-size.y/2.0));
}

float circle(vec2 uv, vec2 pos, float rad) {
	return step(length(uv-pos),rad);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
 vec2 uv = remap(fragCoord.xy);

 float geo = 0.0;

 int rectCount = 10;
 for (int i=0;i<rectCount;i++) {
 	float val = float(i) / float(rectCount);
 	vec2 pos = vec2(sin(iTime+2.0*PI*val)*0.5+0.5,cos(iTime+2.0*PI*val)*0.5+0.5);
 	geo += circle(uv,pos,0.03);
 }

 geo += rect(uv,vec2(0.5),vec2(0.5),iTime);

 vec3 col = vec3(uv,1.0);

 fragColor = vec4(col * geo, 1.0);
}
