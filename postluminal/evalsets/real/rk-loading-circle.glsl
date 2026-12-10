// MIT - Robert Kossessa - https://github.com/Robert-K/ShaderEditor-examples/blob/daa9a2b87e124aa958d7b0d82a6f48aefdd9b1e0/Shaders/Loading%20Circle.glsl
#define PI 3.14159

#define THICCNESS 0.06
#define RADIUS 0.2
#define SPEED 4.0

vec2 remap(vec2 coord) {
	if (iResolution.xy.x>iResolution.xy.y) {
		return coord / iResolution.xy * vec2(iResolution.xy.x/iResolution.xy.y,1.0);
	} else {
		return coord / iResolution.xy * vec2(1.0,iResolution.xy.y/iResolution.xy.x);
	}
}

float circle(vec2 uv, vec2 pos, float rad) {
	return step(length(uv-pos),rad);
}

float ring(vec2 uv, vec2 pos, float innerRad, float outerRad) {
	return step(length(uv-pos),outerRad)*step(innerRad,length(uv-pos));
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
 vec2 uv = remap(fragCoord.xy);

 float geo = 0.0;

 vec2 center = vec2(0.5,0.975);

 geo += ring(uv,center,RADIUS-THICCNESS,RADIUS);

 float rot = -iTime * SPEED;

 uv = vec2((uv.x - center.x), uv.y - center.y) * mat2(cos(rot), sin(rot), -sin(rot), cos(rot));

 float a = atan(uv.x,uv.y)*PI*0.05;

 a += 0.5;

 a = max(a,circle(uv,vec2(0.0,-RADIUS+THICCNESS/2.0),THICCNESS/2.0));

 fragColor = vec4(vec3(a*geo), 1.0);
}
