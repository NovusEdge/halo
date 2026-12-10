/** Runs one GLSL ES 3.00 fragment shader over the whole canvas. No geometry is uploaded: three vertices, placed
 * from gl_VertexID, make one triangle that covers the viewport. */

export type Mouse = [x: number, y: number, z: number, w: number];
export interface LiveInputs {
  time: number;
  timeDelta: number;
  frame: number;
  mouse: Mouse;
}
export interface LiveShader {
  draw(inputs: LiveInputs): void;
  dispose(): void;
}

const VERTEX = `#version 300 es
void main() {
  vec2 corner = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
}`;

// Which input a uniform takes is read from its name, so a wrapper that renames iTime to u_time still runs.
// timeDelta is tested before time, which it contains.
const INPUT_BY_NAME: [RegExp, keyof LiveInputs | "resolution"][] = [
  [/time_?delta/i, "timeDelta"],
  [/time/i, "time"],
  [/resolution/i, "resolution"],
  [/mouse/i, "mouse"],
  [/frame/i, "frame"],
];

function compile(gl: WebGL2RenderingContext, type: number, source: string): WebGLShader {
  const shader = gl.createShader(type)!;
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader) || "the shader did not compile");
  return shader;
}

/** Throws an Error whose message is the driver's log when the browser has no WebGL2 or the shader does not build.
 * `uniformNames`, when it names any of the program's uniforms, limits which of them are set. */
export function createLiveShader(canvas: HTMLCanvasElement, fragmentSource: string, uniformNames: string[] = []): LiveShader {
  const gl = canvas.getContext("webgl2", { antialias: false, alpha: false });
  if (!gl) throw new Error("this browser has no WebGL2");
  const program = gl.createProgram();
  gl.attachShader(program, compile(gl, gl.VERTEX_SHADER, VERTEX));
  gl.attachShader(program, compile(gl, gl.FRAGMENT_SHADER, fragmentSource.trimStart()));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program) || "the shader did not link");
  gl.useProgram(program);
  gl.bindVertexArray(gl.createVertexArray());

  const active = Array.from({ length: gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS) }, (_, index) => gl.getActiveUniform(program, index)!);
  const listed = active.filter((uniform) => uniformNames.includes(uniform.name));
  const setters: ((inputs: LiveInputs) => void)[] = [];
  for (const { name, type } of listed.length ? listed : active) {
    const input = INPUT_BY_NAME.find(([pattern]) => pattern.test(name))?.[1];
    const at = gl.getUniformLocation(program, name);
    if (!input || !at) continue;
    if (input === "resolution") {
      if (type === gl.FLOAT_VEC2) setters.push(() => gl.uniform2f(at, canvas.width, canvas.height));
      else setters.push(() => gl.uniform3f(at, canvas.width, canvas.height, 1));
    } else if (input === "mouse") setters.push(({ mouse }) => gl.uniform4f(at, ...mouse));
    else if (type === gl.INT) setters.push((inputs) => gl.uniform1i(at, inputs[input]));
    else setters.push((inputs) => gl.uniform1f(at, inputs[input]));
  }

  return {
    draw(inputs) {
      gl.viewport(0, 0, canvas.width, canvas.height);
      for (const set of setters) set(inputs);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    },
    // Browsers cap live WebGL contexts per page; a canvas that leaves the page gives its context back at once.
    dispose: () => gl.getExtension("WEBGL_lose_context")?.loseContext(),
  };
}
