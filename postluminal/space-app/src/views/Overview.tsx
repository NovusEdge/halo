import { useEffect, useRef, useState, type CSSProperties } from "react";
import { NumberTicker } from "../components/ui/number-ticker";
import { SpotlightCard } from "../components/ui/spotlight-card";
import { HELD_OUT_SET, METRICS, percent, ratesBySet, type Clip, type Entry, type HeadlineRow, type Labels, type LoadedGallery } from "../gallery";
import { useReducedMotion } from "../hooks";

const TILES = 8;

function Rate({ row, labels, kind }: { row: HeadlineRow; labels: Labels; kind: string }) {
  return (
    <div>
      <p className="kind">{kind}</p>
      <div className="rate">
        <NumberTicker className="from" value={Number(percent(row.base_pass, row.base_n))} suffix="%" />
        <svg className="arrow" viewBox="0 0 24 16" role="img" aria-label="to">
          <path d="M1 8h21M16 2l6 6-6 6" />
        </svg>
        <NumberTicker value={Number(percent(row.tuned_pass, row.tuned_n))} suffix="%" delay={0.15} />
        <span className="who">{labels.base}</span>
        <span className="who after">{labels.tuned}</span>
      </div>
    </div>
  );
}

function Headline({ rows, labels }: { rows: HeadlineRow[]; labels: Labels }) {
  const heldOut = ratesBySet(rows).get(HELD_OUT_SET);
  if (!heldOut?.first) return null;
  // A gallery built before the 10-attempt runs has only the 3-attempt row.
  const retried = heldOut.within10 ? "within10" : "within3";
  const retriedRow = heldOut[retried];
  return (
    <>
      <div className="numbers">
        <Rate row={heldOut.first} labels={labels} kind={METRICS.first} />
        {retriedRow && <Rate row={retriedRow} labels={labels} kind={METRICS[retried]} />}
      </div>
      <p className="note">{`Share of ${heldOut.first.base_n} held-out shaders ported correctly. ${labels.base} is the model before training, ${labels.tuned} is the same model after.`}</p>
    </>
  );
}

function TileVideo({ clip, register }: { clip: Clip; register: (video: HTMLVideoElement | null) => void }) {
  return (
    <video ref={register} muted loop playsInline preload="none">
      <source src={`gallery/${clip.webm}`} type="video/webm" />
      <source src={`gallery/${clip.mp4}`} type="video/mp4" />
    </video>
  );
}

function Wall({ shown, total, aspect }: { shown: Entry[]; total: number; aspect: number }) {
  const reducedMotion = useReducedMotion();
  const [wantsPlay, setWantsPlay] = useState(true);
  const videos = useRef(new Map<string, HTMLVideoElement>());
  const onScreen = useRef(new Set<HTMLVideoElement>());
  const hasVideos = !reducedMotion && shown.some((entry) => entry.media.tile);

  // Tiles play only while on screen.
  const apply = useRef(() => {});
  apply.current = () => {
    for (const video of videos.current.values()) {
      if (wantsPlay && onScreen.current.has(video)) video.play().catch(() => {});
      else video.pause();
    }
  };
  useEffect(() => apply.current(), [wantsPlay]);
  useEffect(() => {
    if (!hasVideos) return undefined;
    const observer = new IntersectionObserver(
      (seen) => {
        for (const { target, isIntersecting } of seen) {
          if (isIntersecting) onScreen.current.add(target as HTMLVideoElement);
          else onScreen.current.delete(target as HTMLVideoElement);
        }
        apply.current();
      },
      { threshold: 0.2 },
    );
    for (const video of videos.current.values()) observer.observe(video);
    return () => observer.disconnect();
  }, [hasVideos, shown]);

  return (
    <div className="wall-box" style={{ "--aspect": aspect } as CSSProperties}>
      <div className="wall">
        {shown.map((entry) => (
          <SpotlightCard className="tile" key={entry.id} href={`#${encodeURIComponent(entry.id)}`} aria-label={`Open ${entry.id} in the viewer`}>
            {/* The poster is the whole three-panel clip; the stylesheet crops it to its last panel, the tuned port. */}
            <img src={`gallery/${entry.media.webp}`} alt="" loading="lazy" />
            {entry.media.tile && !reducedMotion && (
              <TileVideo
                clip={entry.media.tile}
                register={(video) => {
                  if (video) videos.current.set(entry.id, video);
                  else videos.current.delete(entry.id);
                }}
              />
            )}
            <span className="tag" aria-hidden="true">
              {entry.id}
            </span>
          </SpotlightCard>
        ))}
      </div>
      <div className="wall-foot">
        {hasVideos && (
          <button type="button" className="plain" onClick={() => setWantsPlay(!wantsPlay)}>
            {wantsPlay ? "Pause" : "Play"}
          </button>
        )}
        <a className="more" href="#viewer">
          {`See all ${total} `}
          <span aria-hidden="true">→</span>
        </a>
      </div>
    </div>
  );
}

export function Overview({ gallery }: { gallery: LoadedGallery }) {
  const { data, labels, panel } = gallery;
  const passing = data.entries.filter((entry) => entry.tuned.pass_at_1);
  const realFirst = [...passing.filter((entry) => entry.set === "set3"), ...passing.filter((entry) => entry.set !== "set3")];
  return (
    <>
      {Array.isArray(data.headline) && <Headline rows={data.headline} labels={labels} />}
      {passing.length > 0 && <Wall shown={realFirst.slice(0, TILES)} total={data.entries.length} aspect={panel.width / panel.height} />}
    </>
  );
}
