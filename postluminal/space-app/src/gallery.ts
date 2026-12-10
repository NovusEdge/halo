export type SideKey = "base" | "tuned";
export type Outcome = "both" | "tuned_only" | "base_only" | "neither";
export type Labels = Record<SideKey, string>;

export interface Clip {
  webm: string;
  mp4: string;
}

/** One try of the harness's retry loop. error_line is the first compiler error line or the mismatch reason. */
export interface Attempt {
  attempt: number;
  passed: boolean;
  failure: string | null;
  error_line: string | null;
}

/** Which result of the retry loop the page shows: the last attempt made, or the first. */
export type Stage = "final" | "first";

export interface Side {
  port: string | null;
  pass_at_1: boolean;
  passed_at: number | null;
  compiled: boolean | null;
  compile_error: string | null;
  failure: string | null;
  message?: string | null;
  share_within?: number;
  attempts?: Attempt[];
  final_attempt?: number;
  final_port?: string | null;
  /** Present when the compile fixer was asked about this side: the fixer's model, or null when it did not fix it. */
  fixed_by?: string | null;
}

/** What the Live mode runs: the fragment source the reference renderer compiles, wrapper included, the names of
 * the uniforms it expects, and the tuned port as the Godot player takes it. */
export interface LiveSources {
  reference_frag: string;
  uniforms?: string[] | Record<string, unknown>;
  port_code: string;
}

export interface Entry {
  id: string;
  set: string;
  kind: "real" | "fresh" | "exemplar";
  source: string;
  construct?: string;
  credit?: { author: string; license: string; source_url: string; adaptation?: string };
  media: Clip & { webp: string; tile?: Clip; diff?: Clip; final?: Clip; final_diff?: Clip };
  live?: LiveSources;
  base: Side;
  tuned: Side;
}

export interface Panel {
  width: number;
  height: number;
  gap: number;
  diff_order?: SideKey[];
}

export interface HeadlineRow {
  label: string;
  base_pass: number;
  base_n: number;
  tuned_pass: number;
  tuned_n: number;
}

export type Metric = "first" | "within3" | "within10" | "compiles10";
export const METRICS: Record<Metric, string> = {
  first: "First try",
  within3: "Within 3 tries",
  within10: "Within 10 tries",
  compiles10: "Compiles within 10 tries",
};
// A headline label is a set's title plus one of these endings (gallery.HEADLINE_METRICS). A gallery written
// before the retry rows has first-attempt labels with no ending.
const METRIC_ENDINGS: [ending: string, metric: Metric][] = [
  [", first attempt", "first"],
  [", within 3 attempts", "within3"],
  [", within 10 attempts", "within10"],
  [", compiles within 10 attempts", "compiles10"],
];
/** The label stem of the held-out set (facts.py's title for set4). */
export const HELD_OUT_SET = "Set 4 (held out, new writer)";

export type SetRates = Partial<Record<Metric, HeadlineRow>>;

/** The headline rows by set title, in the order the gallery lists the sets. */
export function ratesBySet(rows: HeadlineRow[]): Map<string, SetRates> {
  const sets = new Map<string, SetRates>();
  for (const row of rows) {
    if (!row.base_n || !row.tuned_n) continue;
    const [ending, metric] = METRIC_ENDINGS.find(([text]) => row.label.endsWith(text)) ?? ["", "first" as const];
    const title = row.label.slice(0, row.label.length - ending.length);
    sets.set(title, { ...sets.get(title), [metric]: row });
  }
  return sets;
}

/** A pass rate as a percentage. A rate short of all or above none never rounds to "100" or "0". */
export function percent(passes: number, n: number, digits = 0): string {
  const step = 10 ** -digits;
  const rounded = Number(((100 * passes) / n).toFixed(digits));
  const shown = passes < n && rounded === 100 ? 100 - step : passes > 0 && rounded === 0 ? step : rounded;
  return shown.toFixed(digits);
}

export function rateCounts(row: HeadlineRow, labels: Labels): string {
  return `${labels.base}: ${row.base_pass} of ${row.base_n}. ${labels.tuned}: ${row.tuned_pass} of ${row.tuned_n}.`;
}

export interface Gallery {
  labels?: Labels;
  counts?: Record<string, { n: number } & Record<Outcome, number>>;
  entries: Entry[];
  panel?: Panel;
  headline?: HeadlineRow[];
  live_player?: { html: string };
  /** Sides that failed every attempt and that the compile fixer could not fix. They are not in entries. */
  still_fails?: { id: string; set: string; side: SideKey; attempts: number; error_line: string | null }[];
  selection_note?: string;
  /** Pairs of set 3 shaders whose first frames correlate above the gallery's look-alike threshold. */
  set3_lookalike_pairs?: { a: string; b: string; correlation: number }[];
}

export const KINDS = { real: "Real shaders (set 3)", fresh: "Fresh generator items", exemplar: "Failures by construct" };
export const NO_PORT = "no port in the reply";
export const NONE = "None in this run.";
export const ORIGINAL = "Original (GLSL reference)";
export const STAGES: Record<Stage, string> = { final: "Final result", first: "First attempt" };
// A clip is three panels side by side: the original, the base port, the tuned port. A gallery written before the
// "panel" field has this geometry (gallery.PANEL, gallery.GAP).
export const DEFAULT_PANEL: Panel = { width: 320, height: 180, gap: 4 };

const OUTCOMES = { both: "Both pass", tuned_only: "Tuned only", base_only: "Base only", neither: "Neither" };
const NOT_SCORED: Record<string, string> = { compile: "does not compile", timeout: "timed out" };
const NOT_SCORED_DEFAULT = "not scored: harness fault";

export function hasAttempts(entry: Entry): boolean {
  return Boolean(entry.base.attempts?.length || entry.tuned.attempts?.length);
}

/** A side without attempts has only its first attempt, so both stages read the same fields. */
export function sidePassed(side: Side, stage: Stage): boolean {
  return stage === "final" && side.attempts?.length ? side.attempts.some((attempt) => attempt.passed) : side.pass_at_1;
}

export function sidePort(side: Side, stage: Stage): string | null {
  return stage === "final" && side.final_port !== undefined ? side.final_port : side.port;
}

/** "Pass", "Pass on attempt 2" or "Fail after 3 attempts" in the final stage; "Pass" or "Fail" in the first. */
export function sideStatus(side: Side, stage: Stage): string {
  const made = side.attempts?.length;
  if (stage === "first" || !made) return side.pass_at_1 ? "Pass" : "Fail";
  const passedAt = side.attempts?.find((attempt) => attempt.passed)?.attempt;
  if (!passedAt) return `Fail after ${made} ${made === 1 ? "attempt" : "attempts"}`;
  return passedAt > 1 ? `Pass on attempt ${passedAt}` : "Pass";
}

const FAILURES: Record<string, string> = { compile: "does not compile", mismatch: "differs from the original", timeout: "timed out" };

/** A side's result in plain words, for a reader who has not seen the harness: "matches the original",
 * "matches on attempt 2", "does not compile". In the final stage it describes the last attempt made. */
export function sideSummary(side: Side, stage: Stage): string {
  const attempts = (stage === "final" && side.attempts) || [];
  const passedAt = attempts.length ? attempts.find((attempt) => attempt.passed)?.attempt : side.pass_at_1 ? 1 : undefined;
  if (passedAt) return passedAt > 1 ? `matches on attempt ${passedAt}` : "matches the original";
  // The model failed every attempt; the port on screen is the compile fixer's, which the harness did not score.
  if (stage === "final" && side.fixed_by) return `fails ${attempts.length} attempts; fixed to compile by ${side.fixed_by}`;
  if (!attempts.length && !side.port) return NO_PORT;
  const failure = attempts.length ? attempts[attempts.length - 1].failure : side.failure;
  return FAILURES[failure ?? ""] ?? "not scored";
}

export function outcome(entry: Entry, stage: Stage): Outcome {
  const base = sidePassed(entry.base, stage);
  const tuned = sidePassed(entry.tuned, stage);
  return base && tuned ? "both" : tuned ? "tuned_only" : base ? "base_only" : "neither";
}

export function outcomeTexts(labels: Labels): Record<Outcome, string> {
  return { ...OUTCOMES, tuned_only: `${labels.tuned} only`, base_only: `${labels.base} only` };
}

export function failureReason(side: Side): string | null {
  if (!side.port) return NO_PORT;
  if (side.compiled === false) return NOT_SCORED[side.failure ?? ""] ?? NOT_SCORED_DEFAULT;
  if (typeof side.share_within === "number") {
    return `renders differently: ${Math.round(side.share_within * 100)}% of pixels within tolerance`;
  }
  return null;
}

export async function fetchText(path: string): Promise<string> {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  return response.text();
}

export interface LoadedGallery {
  data: Gallery;
  labels: Labels;
  panel: Panel;
  /** The Godot web player's page, relative to this one. */
  livePlayerPath: string;
}

export async function loadGallery(): Promise<LoadedGallery> {
  const data: Gallery = JSON.parse(await fetchText("gallery/gallery.json"));
  const labels = data.labels ?? { base: "Base", tuned: "Postluminal" };
  return { data, labels, panel: data.panel ?? DEFAULT_PANEL, livePlayerPath: `live/${data.live_player?.html ?? "index.html"}` };
}
