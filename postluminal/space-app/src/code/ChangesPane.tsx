import { parseDiffFromFile, registerCustomCSSVariableTheme, registerCustomLanguage } from "@pierre/diffs";
import { FileDiff } from "@pierre/diffs/react";
import { useMemo, type CSSProperties } from "react";
import { NO_PORT, sidePort, type Entry, type Labels, type Stage } from "../gallery";
import { useMediaQuery } from "../hooks";
import { SYNTAX_TOKENS, SYNTAX_VARIABLE_PREFIX } from "./highlight";

const THEME = "postluminal";
// The build leaves out the library's own language and theme catalogues (vite.config.ts), so the one language and
// the one theme the diff uses are registered here.
registerCustomLanguage("gdshader", () => import("@shikijs/langs/gdshader"));
// The diff draws tokens in the page's own syntax colours: each of its variables falls back to the matching --syn- one.
registerCustomCSSVariableTheme(
  THEME,
  {
    foreground: "var(--ink)",
    background: "var(--paper-hi)",
    ...Object.fromEntries(SYNTAX_TOKENS.map((token) => [`token-${token}`, `var(${SYNTAX_VARIABLE_PREFIX}token-${token})`])),
  },
  true,
);

const DIFF_STYLE = {
  "--diffs-font-family": 'ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace',
  "--diffs-font-size": "13px",
  "--diffs-line-height": "1.5",
  "--diffs-addition-color-override": "var(--pass)",
  "--diffs-deletion-color-override": "var(--fail)",
} as CSSProperties;

// Both sides are highlighted as a Godot shader: the diff takes one language, and the grammar reads GLSL well.
const file = (name: string, text: string) => ({
  name,
  lang: "gdshader" as const,
  contents: text.split("\n").map((line) => line.trimEnd()).join("\n"),
});

export default function ChangesPane({ entry, labels, stage }: { entry: Entry; labels: Labels; stage: Stage }) {
  const sideBySide = useMediaQuery("(min-width: 900px)");
  const port = sidePort(entry.tuned, stage);
  const fileDiff = useMemo(
    () => (port ? parseDiffFromFile(file("original.glsl", entry.source), file("port.gdshader", port)) : null),
    [entry.source, port],
  );
  if (!fileDiff) return <p className="note">{`${labels.tuned}: ${NO_PORT}.`}</p>;
  const count = (key: "deletionLines" | "additionLines") => fileDiff.hunks.reduce((sum, hunk) => sum + hunk[key], 0);
  return (
    <>
      <p className="note">
        {`Original to ${labels.tuned}: ${count("deletionLines")} lines removed (−), ${count("additionLines")} lines added (+).`}
      </p>
      <div className="diff" role="region" aria-label={`Changes from the original to the ${labels.tuned} port`}>
        <FileDiff
          fileDiff={fileDiff}
          style={DIFF_STYLE}
          options={{
            theme: THEME,
            themeType: "system",
            diffStyle: sideBySide ? "split" : "unified",
            diffIndicators: "classic",
            lineDiffType: "word",
            hunkSeparators: "line-info",
            overflow: "scroll",
            disableFileHeader: true,
          }}
        />
      </div>
    </>
  );
}
