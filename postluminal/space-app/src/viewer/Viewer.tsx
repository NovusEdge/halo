import { useEffect, useMemo, useRef, useState } from "react";
import { CodeArea } from "../code/CodeArea";
import { Mark, Status } from "../components/marks";
import { failureReason, hasAttempts, KINDS, NONE, outcome, outcomeTexts, sidePassed, sideSummary, STAGES, type Entry, type Labels, type LoadedGallery, type Outcome, type Side, type Stage } from "../gallery";
import { ComparePlayer } from "./ComparePlayer";

function Filter({ name, legend, options, value, onChange }: { name: string; legend: string; options: Record<string, string>; value: string; onChange: (value: string) => void }) {
  return (
    <label className="filter">
      {legend}
      <select name={name} value={value} onChange={(event) => onChange(event.target.value)}>
        <option value="">All</option>
        {Object.entries(options).map(([option, text]) => (
          <option key={option} value={option}>
            {text}
          </option>
        ))}
      </select>
    </label>
  );
}

function ListRow({ entry, labels, stage, selected, onSelect }: { entry: Entry; labels: Labels; stage: Stage; selected: boolean; onSelect: () => void }) {
  const row = useRef<HTMLLabelElement>(null);
  useEffect(() => {
    if (selected) row.current?.scrollIntoView({ block: "nearest" });
  }, [selected]);
  return (
    <label className="row" ref={row}>
      <input type="radio" name="shader" value={entry.id} checked={selected} onChange={onSelect} />
      <span className="name">
        <code>{entry.id}</code>
        {entry.construct && <small>{entry.construct}</small>}
      </span>
      {(["base", "tuned"] as const).map((key) => (
        <span className="result" key={key}>
          <span className="model">{labels[key]}</span>
          <Mark passed={sidePassed(entry[key], stage)}>{sideSummary(entry[key], stage)}</Mark>
        </span>
      ))}
    </label>
  );
}

function Verdict({ label, side }: { label: string; side: Side }) {
  const reason = side.pass_at_1 ? null : failureReason(side);
  return (
    <div className="verdict">
      <h2>{label}</h2>
      <p>
        <Status side={side} stage="first" />
        {reason && <span className="why">{reason}</span>}
        {!side.pass_at_1 && side.passed_at && <span className="why">{`passes at attempt ${side.passed_at}`}</span>}
      </p>
      {side.compile_error && <code className="error">{side.compile_error}</code>}
      {!side.pass_at_1 && side.message && (
        <details>
          <summary>Harness feedback</summary>
          <pre tabIndex={0}>{side.message}</pre>
        </details>
      )}
    </div>
  );
}

/** A side's result after the retry loop, with the error line of each attempt that failed. */
function FinalVerdict({ label, side }: { label: string; side: Side }) {
  const failed = (side.attempts ?? []).filter((attempt) => !attempt.passed);
  const retried = sidePassed(side, "final") && failed.length > 0;
  return (
    <div className="verdict">
      <h2>{label}</h2>
      <p className={retried ? "retried" : undefined}>
        <Status side={side} stage="final" />
      </p>
      {failed.length > 0 && (
        <details className="attempts">
          <summary>{failed.length === 1 ? "The failed attempt" : `The ${failed.length} failed attempts`}</summary>
          <ul>
            {failed.map(({ attempt, failure, error_line }) => (
              <li key={attempt}>
                {`Attempt ${attempt}: `}
                <code>{error_line ?? failure ?? "no error line"}</code>
              </li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
}

// A word that reads as code: a file name, or an identifier with an underscore, an inner capital, a member or a call.
const WORD = /([\w-]+\.ts\b|[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*(?:\(\w*\))?)/;
const IS_CODE = /_|[a-z][A-Z]|[.(]/;

/** credit.adaptation, the notice of changes a licence such as Apache-2.0 requires. All of its text stays on the
 * page; it is only folded away and split into its "; "-separated changes. */
function Adaptation({ text }: { text: string }) {
  return (
    <details className="adapted">
      <summary>How this shader was adapted</summary>
      <ul>
        {text.split("; ").map((change) => (
          <li key={change}>{change.split(WORD).map((part, index) => (index % 2 && IS_CODE.test(part) ? <code key={index}>{part}</code> : part))}</li>
        ))}
      </ul>
    </details>
  );
}

function DetailHead({ entry, onStep }: { entry: Entry; onStep: Record<"Previous" | "Next", (() => void) | null> }) {
  const sourceUrl = entry.credit?.source_url;
  return (
    <header className="detail-head">
      <div>
        <h1>
          <code>{entry.id}</code>
        </h1>
        <p className="meta">
          {entry.construct && <span>{`first-attempt failure with ${entry.construct}`}</span>}
          {entry.credit && (
            <span>
              {`${entry.credit.author}, ${entry.credit.license}`}
              {sourceUrl?.startsWith("https://") && (
                <>
                  {" · "}
                  <a href={sourceUrl} rel="noopener">
                    source
                  </a>
                </>
              )}
            </span>
          )}
        </p>
        {entry.credit?.adaptation && <Adaptation text={entry.credit.adaptation} />}
      </div>
      <div className="pager">
        {(["Previous", "Next"] as const).map((text) => (
          <button type="button" className="plain" key={text} disabled={!onStep[text]} onClick={onStep[text] ?? undefined}>
            {text}
          </button>
        ))}
      </div>
    </header>
  );
}

interface ViewerProps {
  gallery: LoadedGallery;
  selectedId: string | null;
  onSelect: (id: string) => void;
  stage: Stage;
  onStage: (stage: Stage) => void;
}

export function Viewer({ gallery, selectedId, onSelect, stage, onStage }: ViewerProps) {
  const { data, labels, panel, livePlayerPath } = gallery;
  const [kind, setKind] = useState("");
  const [wantedOutcome, setWantedOutcome] = useState("");
  const [listOpen, setListOpen] = useState(false);
  const shown = useMemo(
    () => data.entries.filter((entry) => (!kind || entry.kind === kind) && (!wantedOutcome || outcome(entry, stage) === (wantedOutcome as Outcome))),
    [data.entries, kind, wantedOutcome, stage],
  );
  // A gallery without attempts has first attempts only, whatever the stage.
  const stageName = STAGES[data.entries.some(hasAttempts) ? stage : "first"];
  const selected = data.entries.find((entry) => entry.id === selectedId) ?? null;
  const position = shown.findIndex((entry) => entry.id === selectedId);

  // A filter that hides the selected shader moves the selection to the first one still listed.
  useEffect(() => {
    if (shown.length && position < 0) onSelect(shown[0].id);
  }, [shown, position, onSelect]);

  const step = (offset: number) => {
    const target = position < 0 ? undefined : shown[position + offset];
    return target ? () => onSelect(target.id) : null;
  };
  function showAll() {
    setKind("");
    setWantedOutcome("");
  }
  const count = `${shown.length} of ${data.entries.length}`;
  return (
    <>
      <aside className={`side${listOpen ? " open" : ""}`} aria-label="Shaders">
        <button type="button" className="browse" aria-expanded={listOpen} onClick={() => setListOpen(!listOpen)}>
          {`Shaders: ${count}`}
        </button>
        <div className="side-body">
          <Filter name="kind" legend="Set" options={KINDS} value={kind} onChange={setKind} />
          <Filter name="outcome" legend={stageName} options={outcomeTexts(labels)} value={wantedOutcome} onChange={setWantedOutcome} />
          <p className="list-head" role="status">{`${count} shaders. Each shows how the port by each model compares with the original.`}</p>
          {/* Closing on pointerup, not click: arrow keys in a radio group also fire click. */}
          <div className="list" role="radiogroup" aria-label="Shaders" onPointerUp={() => setListOpen(false)}>
            {(Object.keys(KINDS) as Entry["kind"][]).map((groupKind) => {
              const group = shown.filter((entry) => entry.kind === groupKind);
              if (!group.length) return null;
              return (
                <div role="group" aria-labelledby={`group-${groupKind}`} key={groupKind}>
                  <h2 className="group" id={`group-${groupKind}`}>
                    {KINDS[groupKind]}
                    <span>{group.length}</span>
                  </h2>
                  {group.map((entry) => (
                    <ListRow key={entry.id} entry={entry} labels={labels} stage={stage} selected={entry.id === selectedId} onSelect={() => onSelect(entry.id)} />
                  ))}
                </div>
              );
            })}
            {!shown.length && (
              <p className="note none">
                {`${NONE} `}
                {data.entries.length > 0 && (
                  <button type="button" className="plain" onClick={showAll}>
                    Show all
                  </button>
                )}
              </p>
            )}
          </div>
        </div>
      </aside>
      <div className="detail">
        {selected ? (
          <>
            <DetailHead entry={selected} onStep={{ Previous: step(-1), Next: step(1) }} />
            <ComparePlayer entry={selected} labels={labels} panel={panel} livePlayerPath={livePlayerPath} stage={stage} onStage={onStage} />
            <section className="verdicts" aria-label={stageName}>
              {(["base", "tuned"] as const).map((key) => {
                const SideVerdict = stage === "final" && selected[key].attempts?.length ? FinalVerdict : Verdict;
                return <SideVerdict key={key} label={labels[key]} side={selected[key]} />;
              })}
            </section>
            <CodeArea entry={selected} labels={labels} stage={stage} />
          </>
        ) : (
          <p className="note">{NONE}</p>
        )}
      </div>
    </>
  );
}
