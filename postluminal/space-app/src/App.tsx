import { MotionConfig } from "motion/react";
import { useCallback, useEffect, useState, type MouseEvent, type ReactNode } from "react";
import { ActivePill } from "./components/ui/active-pill";
import { fetchText, loadGallery, type LoadedGallery, type Stage } from "./gallery";
import { useHash } from "./hooks";
import { Overview } from "./views/Overview";
import { Results } from "./views/Results";
import { Writeup } from "./views/Writeup";
import { Viewer } from "./viewer/Viewer";

const VIEWS = { overview: "Overview", viewer: "Viewer", results: "Results", writeup: "Writeup" };
type View = keyof typeof VIEWS;

// A shader link names the final result; "/first" after the id names the first attempt.
const FIRST = "/first";
const shaderAddress = (id: string, stage: Stage) => `${id}${stage === "first" ? FIRST : ""}`;
const shaderHash = (id: string, stage: Stage) => `#${encodeURIComponent(id)}${stage === "first" ? FIRST : ""}`;

function Loaded<Value>({ value, error, loading, children }: { value: Value | null; error: string | null; loading: string; children: (value: Value) => ReactNode }) {
  if (value) return children(value);
  return <p className="note">{error ? `The page could not load: ${error}` : loading}</p>;
}

export function App() {
  // "" is the overview, a view's name is that view, and anything else is a shader id for the viewer.
  const [hash, setHash] = useHash();
  const view: View = Object.hasOwn(VIEWS, hash) ? (hash as View) : hash ? "viewer" : "overview";
  const [gallery, setGallery] = useState<LoadedGallery | null>(null);
  const [markdown, setMarkdown] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [stage, setStage] = useState<Stage>("final");
  const linkedStage: Stage = hash.endsWith(FIRST) ? "first" : "final";
  const linkedId = linkedStage === "first" ? hash.slice(0, -FIRST.length) : hash;

  useEffect(() => {
    const report = (failure: Error) => setError(failure.message);
    loadGallery().then(setGallery, report);
    fetchText("writeup.md").then(setMarkdown, report);
  }, []);

  const linksShader = gallery?.data.entries.some((entry) => entry.id === linkedId) ?? false;
  const shownId = selectedId ?? gallery?.data.entries[0]?.id ?? null;
  // In the viewer the address always names the shader and the stage on screen, without a history entry per change.
  const show = useCallback(
    (id: string, shownStage: Stage) => {
      setSelectedId(id);
      setStage(shownStage);
      if (view !== "viewer") return;
      history.replaceState(null, "", shaderHash(id, shownStage));
      setHash(shaderAddress(id, shownStage));
    },
    [view, setHash],
  );
  useEffect(() => {
    if (view !== "viewer" || !gallery) return;
    if (linksShader) {
      setSelectedId(linkedId);
      setStage(linkedStage);
    } else if (shownId) show(shownId, stage);
  }, [view, gallery, linksShader, linkedId, linkedStage, shownId, stage, show]);

  const select = useCallback((id: string) => show(id, stage), [show, stage]);
  const showStage = useCallback((shownStage: Stage) => shownId && show(shownId, shownStage), [show, shownId]);

  function skipToContent(event: MouseEvent) {
    // A plain "#main" link would be read as a shader id.
    event.preventDefault();
    document.getElementById("main")?.focus();
  }
  const hrefs: Record<View, string> = { overview: "#", viewer: shownId ? shaderHash(shownId, stage) : "#viewer", results: "#results", writeup: "#writeup" };
  const galleryError = gallery ? null : error;
  return (
    <MotionConfig reducedMotion="user">
      <div className="app" data-view={view}>
        <a className="skip" href="#main" onClick={skipToContent}>
          Skip to content
        </a>
        <header className="top">
          <span className="brand">Postluminal</span>
          <nav aria-label="Views">
            {(Object.keys(VIEWS) as View[]).map((key) => (
              <a href={hrefs[key]} key={key} aria-current={key === view ? "page" : undefined}>
                {key === view && <ActivePill group="views" />}
                <span>{VIEWS[key]}</span>
              </a>
            ))}
          </nav>
        </header>
        <main id="main" tabIndex={-1}>
          <section className="view page wide" hidden={view !== "overview"}>
            <h1>Postluminal ports Shadertoy shaders to Godot.</h1>
            <Loaded value={gallery} error={galleryError} loading="Loading the gallery.">
              {(loaded) => <Overview gallery={loaded} />}
            </Loaded>
          </section>
          <section className="view viewer" hidden={view !== "viewer"}>
            {gallery ? (
              <Viewer gallery={gallery} selectedId={shownId} onSelect={select} stage={stage} onStage={showStage} />
            ) : (
              <div className="detail">
                <Loaded value={gallery} error={galleryError} loading="Loading the gallery.">
                  {() => null}
                </Loaded>
              </div>
            )}
          </section>
          <section className="view page" hidden={view !== "results"}>
            <h1>Results</h1>
            <Loaded value={gallery} error={galleryError} loading="Loading the gallery.">
              {(loaded) => <Results gallery={loaded} />}
            </Loaded>
          </section>
          <section className="view page" hidden={view !== "writeup"}>
            <Loaded value={markdown} error={markdown === null ? error : null} loading="Loading the writeup.">
              {(text) => <Writeup markdown={text} />}
            </Loaded>
          </section>
        </main>
      </div>
    </MotionConfig>
  );
}
