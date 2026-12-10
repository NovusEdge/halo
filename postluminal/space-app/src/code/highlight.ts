import { createCssVariablesTheme, createHighlighterCore, type HighlighterCore } from "shiki/core";
import { createJavaScriptRegexEngine } from "shiki/engine/javascript";
import { useEffect, useState } from "react";

export type CodeLanguage = "glsl" | "gdshader";
export interface CodeToken {
  content: string;
  color?: string;
}

// Token colours are CSS variables (--syn-token-keyword and so on), set per colour scheme in index.css.
export const SYNTAX_VARIABLE_PREFIX = "--syn-";
export const SYNTAX_TOKENS = ["keyword", "string", "string-expression", "constant", "function", "parameter", "comment", "punctuation", "link"];
const THEME = createCssVariablesTheme({ name: "postluminal", variablePrefix: SYNTAX_VARIABLE_PREFIX, fontStyle: true });

let highlighter: Promise<HighlighterCore> | null = null;

function loadHighlighter(): Promise<HighlighterCore> {
  highlighter ??= createHighlighterCore({
    themes: [THEME],
    langs: [import("@shikijs/langs/glsl"), import("@shikijs/langs/gdshader")],
    engine: createJavaScriptRegexEngine(),
  });
  return highlighter;
}

/** The code's lines as coloured tokens, or null until the highlighter has loaded. */
export function useHighlightedLines(code: string, language: CodeLanguage): CodeToken[][] | null {
  const [highlighted, setHighlighted] = useState<{ code: string; lines: CodeToken[][] } | null>(null);
  useEffect(() => {
    let current = true;
    loadHighlighter().then((loaded) => {
      const { tokens } = loaded.codeToTokens(code, { lang: language, theme: "postluminal" });
      if (current) setHighlighted({ code, lines: tokens });
    });
    return () => {
      current = false;
    };
  }, [code, language]);
  return highlighted?.code === code ? highlighted.lines : null;
}
