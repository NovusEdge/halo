import { useEffect, useRef, useState, type PointerEvent } from "react";
import { ORIGINAL, type Labels, type LiveSources, type Panel } from "../gallery";
import { createLiveShader, type LiveShader, type Mouse } from "./liveShader";

const LIVE_NOTE = "Running live in your browser on your GPU. Scores come from the harness renders, which can differ slightly.";

type PlayerState = "checking" | "missing" | "loading" | "compiling" | "compiled" | "failed";
const PLAYER_STATUS: Record<PlayerState, string> = {
  checking: "Looking for the Godot player.",
  missing: "The Godot player is not built yet, so only the original runs here.",
  loading: "Loading the Godot player.",
  compiling: "Compiling the port.",
  compiled: "Compiled.",
  failed: "The port did not compile in the player.",
};

function uniformNames(uniforms: LiveSources["uniforms"]): string[] {
  if (Array.isArray(uniforms)) return uniforms;
  return Object.entries(uniforms ?? {}).flatMap(([key, value]) => (typeof value === "string" ? [key, value] : [key]));
}

interface LivePanelProps {
  shaderId: string;
  live: LiveSources;
  labels: Labels;
  panel: Panel;
  playerPath: string;
  playing: boolean;
  resetCount: number;
}

/** The original in a WebGL2 canvas beside the tuned port in the Godot web player's iframe. The page owns the one
 * clock and the one mouse, and sends both to each side every frame, so the two cannot drift apart. */
export function LivePanel({ shaderId, live, labels, panel, playerPath, playing, resetCount }: LivePanelProps) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const iframe = useRef<HTMLIFrameElement>(null);
  const shader = useRef<LiveShader | null>(null);
  // Shadertoy's iMouse, in pixels of the render size with the origin bottom-left: xy follows a pressed pointer,
  // zw holds where it went down. `clicked` is true for the one frame after the press.
  const pointer = useRef({ x: 0, y: 0, downX: 0, downY: 0, down: false, clicked: false });
  const clock = useRef({ time: 0, frame: 0, redraw: true });
  const isPlaying = useRef(playing);
  isPlaying.current = playing;
  const [shaderError, setShaderError] = useState<string | null>(null);
  const [player, setPlayer] = useState<PlayerState>("checking");
  const [playerReady, setPlayerReady] = useState(false);

  const toPlayer = (message: object) => iframe.current?.contentWindow?.postMessage(message, location.origin);

  useEffect(() => {
    clock.current = { time: 0, frame: 0, redraw: true };
    pointer.current = { x: 0, y: 0, downX: 0, downY: 0, down: false, clicked: false };
  }, [shaderId, resetCount]);

  useEffect(() => {
    if (!canvas.current) return undefined;
    try {
      shader.current = createLiveShader(canvas.current, live.reference_frag, uniformNames(live.uniforms));
      setShaderError(null);
    } catch (failure) {
      setShaderError((failure as Error).message);
    }
    return () => {
      shader.current?.dispose();
      shader.current = null;
    };
  }, [live]);

  useEffect(() => {
    let last = performance.now();
    let animation = requestAnimationFrame(function tick(now) {
      // Capped, so the clock does not leap after the tab was in the background.
      const timeDelta = isPlaying.current ? Math.min((now - last) / 1000, 0.1) : 0;
      last = now;
      const { current: state } = clock;
      if (isPlaying.current || state.redraw) {
        const { x, y, downX, downY, down, clicked } = pointer.current;
        const mouse: Mouse = [x, y, down ? downX : -downX, clicked ? downY : -downY];
        state.time += timeDelta;
        shader.current?.draw({ time: state.time, timeDelta, frame: state.frame, mouse });
        toPlayer({ type: "frame", t: state.time, mouse });
        state.frame += 1;
        state.redraw = false;
        pointer.current.clicked = false;
      }
      animation = requestAnimationFrame(tick);
    });
    return () => cancelAnimationFrame(animation);
  }, []);

  useEffect(() => {
    let current = true;
    fetch(playerPath, { method: "HEAD" }).then(
      (response) => current && setPlayer(response.ok ? "loading" : "missing"),
      () => current && setPlayer("missing"),
    );
    return () => {
      current = false;
    };
  }, [playerPath]);

  useEffect(() => {
    function onMessage(event: MessageEvent) {
      if (event.source !== iframe.current?.contentWindow) return;
      if (event.data?.type === "ready") setPlayerReady(true);
      if (event.data?.type === "compiled") setPlayer(event.data.ok ? "compiled" : "failed");
    }
    addEventListener("message", onMessage);
    return () => removeEventListener("message", onMessage);
  }, []);

  useEffect(() => {
    if (!playerReady) return;
    toPlayer({ type: "load", code: live.port_code });
    setPlayer("compiling");
    clock.current.redraw = true;
  }, [playerReady, live]);

  function track(event: PointerEvent<HTMLElement>) {
    const state = pointer.current;
    if (event.type === "pointerup" || event.type === "pointercancel") {
      state.down = false;
    } else {
      if (event.type === "pointermove" && !state.down) return;
      const box = event.currentTarget.getBoundingClientRect();
      state.x = ((event.clientX - box.left) / box.width) * panel.width;
      state.y = (1 - (event.clientY - box.top) / box.height) * panel.height;
      if (event.type === "pointerdown") {
        event.currentTarget.setPointerCapture(event.pointerId);
        Object.assign(state, { downX: state.x, downY: state.y, down: true, clicked: true });
      }
    }
    clock.current.redraw = true;
  }
  const pointerHandlers = { onPointerDown: track, onPointerMove: track, onPointerUp: track, onPointerCancel: track };

  const hasPlayer = player !== "checking" && player !== "missing";
  return (
    <div className="live">
      <div className={`panels ${hasPlayer ? "two" : "one"}`}>
        <figure className="panel">
          <canvas key={shaderId} ref={canvas} width={panel.width} height={panel.height} role="img" aria-label={`${shaderId}: ${ORIGINAL}, running live`} {...pointerHandlers} />
          <figcaption>
            <span>{ORIGINAL}</span>
            {shaderError && <span role="status">{`The original did not run here: ${shaderError}`}</span>}
          </figcaption>
        </figure>
        {hasPlayer && (
          <figure className="panel">
            <div className="live-frame">
              <iframe ref={iframe} src={playerPath} title={`${shaderId}: ${labels.tuned}, running live`} />
              {/* An iframe keeps its pointer events to itself; this layer reads them for the shared mouse. */}
              <div className="live-pointer" {...pointerHandlers} />
            </div>
            <figcaption>
              <span>{labels.tuned}</span>
              <span role="status">{PLAYER_STATUS[player]}</span>
            </figcaption>
          </figure>
        )}
      </div>
      {!hasPlayer && (
        <p className="note legend" role="status">
          {PLAYER_STATUS[player]}
        </p>
      )}
      <p className="note legend">{LIVE_NOTE}</p>
    </div>
  );
}
