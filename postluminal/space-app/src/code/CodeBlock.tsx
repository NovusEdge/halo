import { useState } from "react";
import { useHighlightedLines, type CodeLanguage, type CodeToken } from "./highlight";

// A block longer than COLLAPSE_ABOVE lines opens showing COLLAPSED_LINES of them. The gap between the two keeps
// the expand control from hiding only a handful of lines.
const COLLAPSED_LINES = 18;
const COLLAPSE_ABOVE = 26;

export function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  async function copy() {
    await navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  }
  return (
    <button type="button" className="copy" onClick={copy}>
      {copied ? "Copied" : "Copy"}
    </button>
  );
}

export function CodeBlock({ title, text, language }: { title: string; text: string; language: CodeLanguage }) {
  const highlighted = useHighlightedLines(text, language);
  const lines: CodeToken[][] = highlighted ?? text.split("\n").map((content) => [{ content }]);
  const collapsible = lines.length > COLLAPSE_ABOVE;
  const [expanded, setExpanded] = useState(false);
  const collapsed = collapsible && !expanded;
  return (
    <div className="codeblock" data-collapsed={collapsed || undefined} style={{ "--collapsed-lines": COLLAPSED_LINES } as React.CSSProperties}>
      <pre tabIndex={0} aria-label={`${title} code`}>
        <code>
          {lines.map((line, index) => (
            <span className="line" key={index}>
              {line.map((token, at) => (
                <span key={at} style={token.color ? { color: token.color } : undefined}>
                  {token.content}
                </span>
              ))}
              {"\n"}
            </span>
          ))}
        </code>
      </pre>
      {collapsible && (
        <button type="button" className="expand" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>
          {expanded ? "Show fewer lines" : `Show all ${lines.length} lines`}
        </button>
      )}
    </div>
  );
}
