"""Does this host's Mesa compile GLSL ES 3.00 strictly in a desktop core context? Run in the render image.

Exit 0: valid ES 3.00 compiles and an implicit int-to-float initializer is refused, so ReferenceRenderer.es300_errors
can rely on Mesa. Exit 1: either check failed, so the strict check needs glslangValidator instead.
"""

import sys

import moderngl

VERTEX = "#version 300 es\nin vec2 in_pos;\nvoid main() { gl_Position = vec4(in_pos, 0.0, 1.0); }\n"
HEADER = "#version 300 es\nprecision highp float;\nprecision highp int;\nout vec4 o;\n"


def main() -> int:
    ctx = moderngl.create_standalone_context(backend="egl")
    print(ctx.info["GL_RENDERER"], "|", ctx.info["GL_VERSION"])
    try:
        ctx.program(vertex_shader=VERTEX, fragment_shader=HEADER + "void main() { o = vec4(1.0); }\n")
    except moderngl.Error as error:
        print("valid ES 3.00 refused:", str(error).strip().splitlines()[-1])
        return 1
    try:
        ctx.program(vertex_shader=VERTEX, fragment_shader=HEADER + "void main() { float x = 1; o = vec4(x); }\n")
    except moderngl.Error as error:
        print("valid ES 3.00 compiles; implicit int to float refused:", str(error).strip().splitlines()[-1])
        return 0
    print("implicit int to float accepted: Mesa does not check ES 3.00 strictly here")
    return 1


if __name__ == "__main__":
    sys.exit(main())
