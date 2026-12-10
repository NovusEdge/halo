import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import { Choice } from "../components/Choice";
import { Mark, Status } from "../components/marks";
import { hasAttempts, ORIGINAL, sidePassed, sideSummary, STAGES, type Entry, type Labels, type Panel, type SideKey, type Stage } from "../gallery";
import { useReducedMotion } from "../hooks";
import { clipSource, drawPanel, type ClipState } from "./clip";
import { LivePanel } from "./LivePanel";

type Mode = "three" | "wipe" | "difference" | "live";

const MODES: Record<Mode, string> = { three: "3-up", wipe: "Wipe", difference: "Difference", live: "Live" };
const DIFFERENCE_KEY = [
  "Black: the same pixels as the original (within 4/255, the pass rule).",
  "Brighter: more different.",
  "Dark red card: the port does not compile, so there is nothing to compare.",
];
const DIFFERENCE_STATES: Record<Exclude<ClipState, "ready">, string> = {
  loading: "Loading the difference clip.",
  failed: "The difference clip could not load.",
};
const PANEL_INDEX: Record<SideKey, number> = { base: 1, tuned: 2 };

function PanelCanvas({ label, register, onResize }: { label: string; register: (canvas: HTMLCanvasElement | null) => void; onResize: () => void }) {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return undefined;
    // One canvas pixel per device pixel. Resizing a canvas resets its context, so the smoothing is set again.
    const sizer = new ResizeObserver(() => {
      canvas.width = Math.round(canvas.clientWidth * devicePixelRatio);
      canvas.height = Math.round(canvas.clientHeight * devicePixelRatio);
      const context = canvas.getContext("2d");
      if (context) context.imageSmoothingQuality = "high";
      onResize();
    });
    sizer.observe(canvas);
    return () => sizer.disconnect();
  }, [onResize]);
  return (
    <canvas
      role="img"
      aria-label={label}
      ref={(canvas) => {
        ref.current = canvas;
        register(canvas);
      }}
    />
  );
}

/** The selected shader in one of three modes. 3-up and Wipe draw the panels of the entry's clip; Difference draws
 * the two panels of its diff clip, which is fetched only while that mode is open; Live runs the shaders themselves
 * and also loads nothing until it is open. With reduced motion nothing plays until the reader asks. In the final
 * stage an entry that needed a retry plays its media.final clips, which have the same layout. */
interface ComparePlayerProps {
  entry: Entry;
  labels: Labels;
  panel: Panel;
  livePlayerPath: string;
  stage: Stage;
  onStage: (stage: Stage) => void;
}

export function ComparePlayer({ entry, labels, panel, livePlayerPath, stage, onStage }: ComparePlayerProps) {
  const reducedMotion = useReducedMotion();
  const [chosenMode, setMode] = useState<Mode>("three");
  const [resetCount, setResetCount] = useState(0);
  const [side, setSide] = useState<SideKey>("tuned");
  const [split, setSplit] = useState(0.5);
  const [wantsPlay, setWantsPlay] = useState(!reducedMotion);
  const [inView, setInView] = useState(true);
  const node = useRef<HTMLElement>(null);
  const canvases = useRef<Record<string, HTMLCanvasElement | null>>({});
  const draw = useRef(() => {});
  const redraw = useCallback(() => draw.current(), []);
  const main = useMemo(() => clipSource(redraw), [redraw]);
  const [diffState, setDiffState] = useState<ClipState>("loading");
  const diff = useMemo(() => clipSource(redraw, setDiffState), [redraw]);

  const diffOrder = Array.isArray(panel.diff_order) ? panel.diff_order : [];
  const modes: Partial<Record<Mode, string>> = { three: MODES.three, wipe: MODES.wipe };
  if (diffOrder.length) modes.difference = MODES.difference;
  if (entry.live) modes.live = MODES.live;
  const finalClip = stage === "final" ? entry.media.final : undefined;
  const diffClip = (finalClip ? entry.media.final_diff : entry.media.diff) ?? null;
  // The first-attempt difference clip would show ports the final stage does not.
  const noFinalDiff = Boolean(finalClip && !diffClip && modes.difference);
  // A mode stays chosen across shaders, and a shader that cannot show it falls back to 3-up.
  const mode = chosenMode in modes && !(noFinalDiff && chosenMode === "difference") ? chosenMode : "three";

  draw.current = () => {
    const canvas = (key: string) => canvases.current[key] ?? null;
    if (mode === "three") for (let index = 0; index < 3; index += 1) drawPanel(canvas(`three-${index}`), main, panel, index, 3);
    if (mode === "difference") diffOrder.forEach((_, index) => drawPanel(canvas(`two-${index}`), diff, panel, index, diffOrder.length));
    if (mode !== "wipe") return;
    drawPanel(canvas("wipe"), main, panel, 0, 3);
    drawPanel(canvas("wipe"), main, panel, PANEL_INDEX[side], 3, split, 1);
  };
  useEffect(() => draw.current());

  useEffect(() => {
    // The poster shows the first attempt, so a final clip preloads its own first frame instead.
    if (finalClip) main.set(finalClip, null, "auto");
    else main.set(entry.media, entry.media.webp);
    return () => main.set(null);
  }, [main, entry, finalClip]);
  useEffect(() => {
    if (mode !== "difference") return undefined;
    // No poster exists for a diff clip, so it preloads: a paused reader still gets its first frame.
    diff.set(diffClip, null, "auto");
    return () => diff.set(null);
  }, [diff, mode, diffClip]);

  // Declared after the two effects above: a clip has to be set before it is told to play.
  useEffect(() => {
    const playing = wantsPlay && inView;
    main.play(playing && (mode === "three" || mode === "wipe"));
    diff.play(playing && mode === "difference");
    if (!playing || mode === "live") return undefined;
    let animation = requestAnimationFrame(function animate() {
      draw.current();
      animation = requestAnimationFrame(animate);
    });
    return () => cancelAnimationFrame(animation);
  }, [main, diff, wantsPlay, inView, mode, entry, finalClip, diffClip]);

  useEffect(() => {
    if (!node.current) return undefined;
    const observer = new IntersectionObserver(([seen]) => setInView(seen.isIntersecting));
    observer.observe(node.current);
    return () => observer.disconnect();
  }, []);

  const register = (key: string) => (canvas: HTMLCanvasElement | null) => {
    canvases.current[key] = canvas;
  };
  const threeUp: [string, SideKey | null][] = [[ORIGINAL, null], [labels.base, "base"], [labels.tuned, "tuned"]];
  return (
    <section className="compare" aria-label="Comparison" ref={node} style={{ "--aspect": panel.width / panel.height } as CSSProperties}>
      <div className="compare-bar">
        {hasAttempts(entry) && <Choice name="stage" legend="Show" options={STAGES} value={stage} onChange={onStage} />}
        <Choice name="mode" legend="View" options={modes} value={mode} onChange={setMode} disabled={noFinalDiff ? ["difference"] : []} />
        {mode === "wipe" && <Choice name="port" legend="Port" options={{ base: labels.base, tuned: labels.tuned }} value={side} onChange={setSide} />}
        <div className="playback">
          {mode === "live" && (
            <button type="button" className="plain" onClick={() => setResetCount(resetCount + 1)}>
              Reset
            </button>
          )}
          <button type="button" className="button" onClick={() => setWantsPlay(!wantsPlay)}>
            {wantsPlay ? "Pause" : "Play"}
          </button>
        </div>
      </div>
      {noFinalDiff && <p className="note">No difference clip for the final ports.</p>}
      {mode === "three" && (
        <div className="panels three">
          {threeUp.map(([title, key], index) => (
            <figure className="panel" key={title}>
              <PanelCanvas label={`${entry.id}: ${title}`} register={register(`three-${index}`)} onResize={redraw} />
              <figcaption>
                <span>{title}</span>
                {key && <Status side={entry[key]} stage={stage} />}
              </figcaption>
            </figure>
          ))}
        </div>
      )}
      {mode === "wipe" && (
        <div className="stage">
          <PanelCanvas label={`${entry.id}: ${ORIGINAL} left of the wipe, ${labels[side]} right of it.`} register={register("wipe")} onResize={redraw} />
          <span className="tag" aria-hidden="true">Original</span>
          <span className="tag right" aria-hidden="true">{labels[side]}</span>
          <div className="divider" aria-hidden="true" style={{ left: `${split * 100}%` }} />
          <input
            type="range"
            min="0"
            max="100"
            step="0.5"
            value={split * 100}
            aria-label="Wipe between the original and the port"
            onChange={(event) => setSplit(Number(event.target.value) / 100)}
          />
        </div>
      )}
      {mode === "difference" && (
        // Three columns like 3-up, so each difference sits where its port does there; the key takes the original's place.
        <div className="panels three">
          <div className="diff-key">
            <h2>Each port against the original</h2>
            <ul>
              {DIFFERENCE_KEY.map((line) => (
                <li key={line}>{line}</li>
              ))}
            </ul>
            {!diffClip && <p>No difference clip for this shader.</p>}
            {diffClip && diffState !== "ready" && <p role="status">{DIFFERENCE_STATES[diffState]}</p>}
          </div>
          {diffClip &&
            diffOrder.map((key, index) => (
              <figure className="panel" key={key}>
                <div className="frame">
                  <PanelCanvas label={`${entry.id}: difference between the original and ${labels[key]}`} register={register(`two-${index}`)} onResize={redraw} />
                  {/* A port that matches leaves its panel black, which reads as a clip that did not load. */}
                  {diffState === "ready" && sidePassed(entry[key], stage) && (
                    <span className="tag" aria-hidden="true">
                      All black: no difference
                    </span>
                  )}
                </div>
                <figcaption>
                  <span>{`${labels[key]} vs. original`}</span>
                  <Mark passed={sidePassed(entry[key], stage)}>{sideSummary(entry[key], stage)}</Mark>
                </figcaption>
              </figure>
            ))}
        </div>
      )}
      {mode === "live" && entry.live && (
        <LivePanel shaderId={entry.id} live={entry.live} labels={labels} panel={panel} playerPath={livePlayerPath} playing={wantsPlay && inView} resetCount={resetCount} />
      )}
    </section>
  );
}
