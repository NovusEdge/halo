"""The near-duplicate rule: token 5-gram Jaccard similarity of 0.8 or more after canonical renaming."""

from postluminal.glsl_text import tokens

NEAR_DUP_JACCARD = 0.8
SHINGLE = 5
# Names that keep their spelling under canonical renaming: GLSL ES 3.00 keywords, types and built-in
# functions, preprocessor words, and the Shadertoy interface. Every other identifier becomes v0, v1, ...
KEPT_NAMES = frozenset(
    """
    attribute const uniform varying layout centroid flat smooth invariant precision lowp mediump highp
    break continue do for while switch case default if else return discard struct in out inout true false
    void bool int uint float vec2 vec3 vec4 ivec2 ivec3 ivec4 uvec2 uvec3 uvec4 bvec2 bvec3 bvec4
    mat2 mat3 mat4 mat2x2 mat2x3 mat2x4 mat3x2 mat3x3 mat3x4 mat4x2 mat4x3 mat4x4 sampler2D sampler3D samplerCube
    radians degrees sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh pow exp log exp2 log2 sqrt
    inversesqrt abs sign floor trunc round roundEven ceil fract mod modf min max clamp mix step smoothstep
    isnan isinf floatBitsToInt floatBitsToUint intBitsToFloat uintBitsToFloat packSnorm2x16 unpackSnorm2x16
    packUnorm2x16 unpackUnorm2x16 packHalf2x16 unpackHalf2x16 length distance dot cross normalize
    faceforward reflect refract matrixCompMult outerProduct transpose determinant inverse lessThan
    lessThanEqual greaterThan greaterThanEqual equal notEqual any all not texture textureLod texelFetch
    textureSize dFdx dFdy fwidth
    define undef ifdef ifndef elif endif version line pragma extension defined
    mainImage iResolution iTime iTimeDelta iFrame iFrameRate iMouse iDate iChannel0 iChannel1 iChannel2
    iChannel3 iChannelResolution iChannelTime iSampleRate gl_FragCoord
    """.split()  # noqa: SIM905 - one name per word reads better than a 160-line literal
)


def canonical_tokens(src: str) -> list[str]:
    names: dict[str, str] = {}
    out = []
    for token in tokens(src):
        if (token[0].isalpha() or token[0] == "_") and token not in KEPT_NAMES:
            token = names.setdefault(token, f"v{len(names)}")
        out.append(token)
    return out


def shingles(src: str) -> frozenset[int]:
    # hash() is salted per process; shingle sets are compared within one process and never stored.
    toks = canonical_tokens(src)
    if len(toks) < SHINGLE:
        return frozenset({hash(tuple(toks))})
    return frozenset(hash(tuple(toks[i : i + SHINGLE])) for i in range(len(toks) - SHINGLE + 1))


def jaccard(a: frozenset[int], b: frozenset[int]) -> float:
    shared = len(a & b)
    union = len(a) + len(b) - shared
    return shared / union if union else 1.0


class NearDupIndex:
    """Shingle sets of kept shaders; a candidate is a near-duplicate when one of them reaches NEAR_DUP_JACCARD."""

    def __init__(self) -> None:
        self._sets: list[frozenset[int]] = []

    def __len__(self) -> int:
        return len(self._sets)

    def add(self, src: str) -> None:
        self._sets.append(shingles(src))

    def is_near_dup(self, src: str) -> bool:
        candidate = shingles(src)
        for kept in self._sets:
            small, big = sorted((len(candidate), len(kept)))
            # Jaccard cannot exceed small / big, so most pairs are skipped without an intersection.
            if small < NEAR_DUP_JACCARD * big:
                continue
            if jaccard(candidate, kept) >= NEAR_DUP_JACCARD:
                return True
        return False
