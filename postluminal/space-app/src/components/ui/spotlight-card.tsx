// Adapted from React Bits "Spotlight Card": https://reactbits.dev/components/spotlight-card
// Source: https://reactbits.dev/r/SpotlightCard-TS-TW.json (SpotlightCard/SpotlightCard.tsx)
// Licence: MIT + Commons Clause License Condition v1.0, Copyright (c) 2026 David Haz.
// Full text in THIRD_PARTY_COMPONENTS.txt and at https://github.com/DavidHDev/react-bits/blob/main/LICENSE.md
// Changes: reduced to the pointer-following light and the lit edge, drawn over the card's content because the
// content here is a clip that fills the card; rendered as a link; no smoothing loop, grain, beam or ambient drift.
import { useRef, type AnchorHTMLAttributes, type CSSProperties, type PointerEvent } from "react";

type SpotlightCardProps = AnchorHTMLAttributes<HTMLAnchorElement> & {
  spotlightColor?: string;
  spotlightSize?: number;
  intensity?: number;
  borderGlow?: number;
};

const RING =
  "pointer-events-none absolute inset-0 z-[2] rounded-[inherit] p-px opacity-0 transition-opacity duration-300 ease-out " +
  "group-hover/spot:opacity-(--spot-edge) " +
  "[mask:linear-gradient(#000_0_0)_content-box_exclude,linear-gradient(#000_0_0)]";

export function SpotlightCard({
  children,
  className = "",
  style,
  spotlightColor = "#ffffff",
  spotlightSize = 220,
  intensity = 0.16,
  borderGlow = 0.75,
  ...rest
}: SpotlightCardProps) {
  const rootRef = useRef<HTMLAnchorElement>(null);
  function follow(event: PointerEvent<HTMLAnchorElement>) {
    const root = rootRef.current;
    if (!root) return;
    const box = root.getBoundingClientRect();
    root.style.setProperty("--spot-x", `${event.clientX - box.left}px`);
    root.style.setProperty("--spot-y", `${event.clientY - box.top}px`);
  }
  const light = (size: number) =>
    `radial-gradient(circle ${size}px at var(--spot-x, 50%) var(--spot-y, 50%), ${spotlightColor}, transparent)`;
  return (
    <a
      ref={rootRef}
      onPointerMove={follow}
      className={`group/spot relative isolate block overflow-hidden ${className}`}
      style={{ "--spot-fill": intensity, "--spot-edge": borderGlow, ...style } as CSSProperties}
      {...rest}
    >
      {children}
      <span
        className="pointer-events-none absolute inset-0 z-[2] rounded-[inherit] opacity-0 transition-opacity duration-300 ease-out group-hover/spot:opacity-(--spot-fill)"
        style={{ background: light(spotlightSize) }}
        aria-hidden="true"
      />
      <span className={RING} style={{ background: light(spotlightSize * 0.6) }} aria-hidden="true" />
    </a>
  );
}
