import type { ReactNode } from "react";
import { sidePassed, sideStatus, type Side, type Stage } from "../gallery";

const ICONS = { pass: "M3 8.5l3.2 3.2L13 4.8", fail: "M4 4l8 8M12 4l-8 8" };

export function Mark({ passed, children }: { passed: boolean; children: ReactNode }) {
  const result = passed ? "pass" : "fail";
  return (
    <span className={`mark ${result}`}>
      <svg viewBox="0 0 16 16" className="icon" aria-hidden="true">
        <path d={ICONS[result]} />
      </svg>
      {children}
    </span>
  );
}

export function Status({ side, stage }: { side: Side; stage: Stage }) {
  return <Mark passed={sidePassed(side, stage)}>{sideStatus(side, stage)}</Mark>;
}
