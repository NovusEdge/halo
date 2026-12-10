import { lazy, Suspense, useState } from "react";
import { ActivePill } from "../components/ui/active-pill";
import { NO_PORT, sidePort, type Entry, type Labels, type Stage } from "../gallery";
import { CodeBlock, CopyButton } from "./CodeBlock";
import type { CodeLanguage } from "./highlight";

// The diff library is the page's largest chunk; it loads when the Changes tab is first opened.
const ChangesPane = lazy(() => import("./ChangesPane"));

type Tab = "original" | "base" | "tuned" | "changes";

function Listing({ title, text, language }: { title: string; text: string | null; language: CodeLanguage }) {
  if (!text) return <p className="note">{`${title}: ${NO_PORT}.`}</p>;
  return <CodeBlock title={title} text={text} language={language} />;
}

export function CodeArea({ entry, labels, stage }: { entry: Entry; labels: Labels; stage: Stage }) {
  const [tab, setTab] = useState<Tab>("original");
  const titles: Record<Tab, string> = { original: "Original", base: labels.base, tuned: labels.tuned, changes: "Changes" };
  const ports = { base: sidePort(entry.base, stage), tuned: sidePort(entry.tuned, stage) };
  const shownText = { original: entry.source, ...ports, changes: null }[tab];
  return (
    <section className="code">
      <h2>Code</h2>
      <div className="code-bar">
        <div className="tabs" role="group" aria-label="Which code to show">
          {(Object.keys(titles) as Tab[]).map((key) => (
            <button type="button" key={key} aria-pressed={key === tab} onClick={() => setTab(key)}>
              {key === tab && <ActivePill group="code" />}
              <span>{titles[key]}</span>
            </button>
          ))}
        </div>
        {shownText && <CopyButton text={shownText} />}
      </div>
      <div className="pane" key={`${entry.id} ${tab} ${stage}`}>
        {tab === "original" && <Listing title="Original" text={entry.source} language="glsl" />}
        {tab === "base" && <Listing title={labels.base} text={ports.base} language="gdshader" />}
        {tab === "tuned" && <Listing title={labels.tuned} text={ports.tuned} language="gdshader" />}
        {tab === "changes" && (
          <Suspense fallback={<p className="note">Loading the changes.</p>}>
            <ChangesPane entry={entry} labels={labels} stage={stage} />
          </Suspense>
        )}
      </div>
    </section>
  );
}
