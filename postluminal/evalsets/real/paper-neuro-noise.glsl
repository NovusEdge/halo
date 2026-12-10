// Apache-2.0 - Paper (paper-design/shaders contributors) - https://github.com/paper-design/shaders/blob/0b37965274993bdc37217cdb70bbbed6360a3b40/packages/shaders/src/shaders/neuro-noise.ts
const vec4 u_colorFront = vec4(1., 1., 1., 1.);
const vec4 u_colorMid = vec4(0.2784, 0.651, 1., 1.);
const vec4 u_colorBack = vec4(0., 0., 0., 1.);
const float u_brightness = .05;
const float u_contrast = .3;
const float u_scale = 1.0;
vec2 patternUV(vec2 fragCoord) {
  return (fragCoord - .5 * iResolution.xy) / u_scale * .01;
}


vec2 rotate(vec2 uv, float th) {
  return mat2(cos(th), sin(th), -sin(th), cos(th)) * uv;
}

float neuroShape(vec2 uv, float t) {
  vec2 sine_acc = vec2(0.);
  vec2 res = vec2(0.);
  float scale = 8.;

  for (int j = 0; j < 15; j++) {
    uv = rotate(uv, 1.);
    sine_acc = rotate(sine_acc, 1.);
    vec2 layer = uv * scale + float(j) + sine_acc - t;
    sine_acc += sin(layer);
    res += (.5 + .5 * cos(layer)) / scale;
    scale *= (1.2);
  }
  return res.x + res.y;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
  vec2 shape_uv = patternUV(fragCoord);
  shape_uv *= .13;

  float t = .5 * iTime;

  float noise = neuroShape(shape_uv, t);

  noise = (1. + u_brightness) * noise * noise;
  noise = pow(noise, .7 + 6. * u_contrast);
  noise = min(1.4, noise);

  float blend = smoothstep(0.7, 1.4, noise);

  vec4 frontC = u_colorFront;
  frontC.rgb *= frontC.a;
  vec4 midC = u_colorMid;
  midC.rgb *= midC.a;
  vec4 blendFront = mix(midC, frontC, blend);

  float safeNoise = max(noise, 0.0);
  vec3 color = blendFront.rgb * safeNoise;
  float opacity = clamp(blendFront.a * safeNoise, 0., 1.);

  vec3 bgColor = u_colorBack.rgb * u_colorBack.a;
  color = color + bgColor * (1. - opacity);
  opacity = opacity + u_colorBack.a * (1. - opacity);

  
  color += 1. / 256. * (fract(sin(dot(.014 * fragCoord, vec2(12.9898, 78.233))) * 43758.5453123) - .5);

  fragColor = vec4(color, opacity);
}
