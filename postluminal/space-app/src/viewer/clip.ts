import type { Clip, Panel } from "../gallery";

export function clipVideo(media: Clip, preload: "none" | "auto" = "none"): HTMLVideoElement {
  const video = document.createElement("video");
  video.loop = true;
  video.playsInline = true;
  video.muted = true;
  video.preload = preload;
  for (const [file, type] of [[media.webm, "video/webm"], [media.mp4, "video/mp4"]]) {
    const source = document.createElement("source");
    source.src = `gallery/${file}`;
    source.type = type;
    video.append(source);
  }
  return video;
}

export type Frame = [image: CanvasImageSource, width: number, height: number];

let offstage: HTMLElement | null = null;

/** Where a clip's video element lives while canvases draw from it. Chrome does not reliably decode a video that
 * is outside the document: the difference clip sometimes stayed at its metadata and never gave a frame. So the
 * element is in the page, one pixel large and transparent, which Chrome still counts as on screen. */
function offstageHolder(): HTMLElement {
  if (!offstage) {
    offstage = document.createElement("div");
    offstage.setAttribute("aria-hidden", "true");
    offstage.style.cssText = "position:fixed;left:0;top:0;width:1px;height:1px;overflow:hidden;opacity:0;pointer-events:none";
    document.body.append(offstage);
  }
  return offstage;
}

export type ClipState = "loading" | "ready" | "failed";

export interface ClipSource {
  set(media: Clip | null, posterPath?: string | null, preload?: "none" | "auto"): void;
  frame(): Frame | null;
  play(on: boolean): void;
}

/** One clip and, until it has a frame, its poster. Canvases draw from frame(), so every panel of a clip shows the
 * same instant. */
export function clipSource(onFrame: () => void, onState?: (state: ClipState) => void): ClipSource {
  let video: HTMLVideoElement | null = null;
  let poster: HTMLImageElement | null = null;
  return {
    set(media, posterPath = null, preload = "none") {
      if (video) {
        video.pause();
        video.replaceChildren();
        video.load();
        video.remove();
      }
      video = poster = null;
      if (media) {
        const created = clipVideo(media, preload);
        // A clip that was replaced can still fire its events; only the current one reports.
        const report = (state: ClipState) => video === created && onState?.(state);
        created.addEventListener("loadeddata", () => {
          report("ready");
          onFrame();
        });
        // The browser tries the sources in order, so only an error on the last one means no file played.
        created.lastElementChild?.addEventListener("error", () => report("failed"));
        video = created;
        offstageHolder().append(created);
        report("loading");
      }
      if (posterPath) {
        poster = new Image();
        poster.addEventListener("load", onFrame);
        poster.src = `gallery/${posterPath}`;
      }
    },
    frame() {
      if (video && video.readyState >= 2) return [video, video.videoWidth, video.videoHeight];
      if (poster?.complete && poster.naturalWidth) return [poster, poster.naturalWidth, poster.naturalHeight];
      return null;
    },
    play(on) {
      if (on) video?.play().catch(() => {});
      else video?.pause();
    },
  };
}

/** Draws the part of one panel between two fractions of its width; the wipe draws two parts on one canvas. The
 * source rectangle scales with the file's real width, so a clip encoded at another size still crops correctly. */
export function drawPanel(canvas: HTMLCanvasElement | null, source: ClipSource, panel: Panel, index: number, panelCount: number, from = 0, to = 1) {
  if (!canvas?.width) return;
  const context = canvas.getContext("2d");
  if (!context) return;
  const current = source.frame();
  if (!current) {
    context.clearRect(0, 0, canvas.width, canvas.height);
    return;
  }
  const [image, width, height] = current;
  const scale = width / (panelCount * panel.width + (panelCount - 1) * panel.gap);
  const panelWidth = panel.width * scale;
  const left = index * (panel.width + panel.gap) * scale;
  context.drawImage(image, left + panelWidth * from, 0, panelWidth * (to - from), height, canvas.width * from, 0, canvas.width * (to - from), canvas.height);
}
