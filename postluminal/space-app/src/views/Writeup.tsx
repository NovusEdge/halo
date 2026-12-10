import { marked } from "marked";
import { useEffect, useMemo, useRef } from "react";

function link(href: string, text: string): HTMLAnchorElement {
  const anchor = document.createElement("a");
  anchor.href = href;
  anchor.textContent = text;
  return anchor;
}

/** The owner's writeup.md. It is the one place the page renders HTML from a string: the gallery's fields are
 * always rendered as text. */
export function Writeup({ markdown }: { markdown: string }) {
  const article = useRef<HTMLElement>(null);
  const html = useMemo(() => marked.parse(markdown, { async: false }), [markdown]);
  useEffect(() => {
    const placeholder = article.current?.querySelector("#gallery");
    if (!placeholder) return;
    const pointer = document.createElement("p");
    pointer.className = "note";
    pointer.append("The clips are in the ", link("#viewer", "Viewer"), ". The counts are in ", link("#results", "Results"), ".");
    placeholder.replaceChildren(pointer);
  }, [html]);
  return <article id="writeup" ref={article} dangerouslySetInnerHTML={{ __html: html }} />;
}
