import { KINDS, METRICS, NONE, outcomeTexts, percent, rateCounts, ratesBySet, type Gallery, type HeadlineRow, type Labels, type LoadedGallery, type Metric, type Outcome } from "../gallery";

function RatesTable({ rows, labels }: { rows: HeadlineRow[]; labels: Labels }) {
  const sets = [...ratesBySet(rows)];
  if (!sets.length) return null;
  const metrics = (Object.keys(METRICS) as Metric[]).filter((metric) => sets.some(([, rates]) => rates[metric]));
  return (
    <div className="rates">
      <p className="note">{`Share of each test set ported correctly, before training → after: ${labels.base} → ${labels.tuned}. Hover a cell for the counts.`}</p>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th scope="col">Test set</th>
              <th scope="col">Shaders</th>
              {metrics.map((metric) => (
                <th scope="col" key={metric}>
                  {METRICS[metric]}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {sets.map(([title, rates]) => (
              <tr key={title}>
                <th scope="row">{title}</th>
                <td>{Object.values(rates)[0].base_n}</td>
                {metrics.map((metric) => {
                  const row = rates[metric];
                  if (!row) return <td key={metric} className="absent">not run</td>;
                  return (
                    <td key={metric} title={rateCounts(row, labels)}>
                      <span className="from">{`${percent(row.base_pass, row.base_n, 1)}% → `}</span>
                      {`${percent(row.tuned_pass, row.tuned_n, 1)}%`}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function StillFails({ items, labels }: { items: NonNullable<Gallery["still_fails"]>; labels: Labels }) {
  if (!items.length) return null;
  const attemptCounts = new Set(items.map((item) => item.attempts));
  return (
    <div className="still-fails">
      <h2>{attemptCounts.size === 1 ? `Still fails after ${items[0].attempts} attempts` : "Still fails after every attempt"}</h2>
      <p className="note">No attempt compiled, and the compile fix did not help, so the viewer has no clip of these.</p>
      <ul>
        {items.map((item) => (
          <li key={`${item.id} ${item.side}`}>
            <code>{item.id}</code>
            {` (${item.set}), ${labels[item.side]}`}
            {attemptCounts.size > 1 && `, ${item.attempts} attempts`}
            {item.error_line && (
              <>
                {": "}
                <code>{item.error_line}</code>
              </>
            )}
          </li>
        ))}
      </ul>
    </div>
  );
}

function SelectionNotes({ data }: { data: Gallery }) {
  const pairs = Array.isArray(data.set3_lookalike_pairs) ? data.set3_lookalike_pairs : [];
  if (!data.selection_note && !pairs.length) return null;
  return (
    <ul className="note selection">
      {data.selection_note && <li>{`How the viewer's shaders were picked: ${data.selection_note}.`}</li>}
      {pairs.map(({ a, b, correlation }) => (
        <li key={`${a} ${b}`}>{`${a} and ${b} look alike (correlation ${correlation.toFixed(2)}). Both are kept because set 3 is used whole.`}</li>
      ))}
    </ul>
  );
}

export function Results({ gallery }: { gallery: LoadedGallery }) {
  const { data, labels } = gallery;
  const counts = data.counts ?? {};
  const headline = Array.isArray(data.headline) ? data.headline : [];
  if (!Object.keys(counts).length && !headline.length) return <p className="note">{NONE}</p>;
  const texts = Object.entries(outcomeTexts(labels)) as [Outcome, string][];
  const setNames: Record<string, string> = {};
  for (const entry of data.entries) if (entry.kind !== "exemplar") setNames[entry.set] ??= KINDS[entry.kind];
  return (
    <div className="outcomes">
      <RatesTable rows={headline} labels={labels} />
      {Array.isArray(data.still_fails) && <StillFails items={data.still_fails} labels={labels} />}
      {Object.keys(counts).length > 0 && <p className="note">First-attempt outcomes over every item that both runs scored.</p>}
      {Object.entries(counts).map(([set, count]) => (
        <div className="set" key={set}>
          <h2>
            {setNames[set] && `${setNames[set]} `}
            <code>{set}</code>
            <span className="n">{`${count.n} items`}</span>
          </h2>
          <div className="bar" aria-hidden="true">
            {texts.map(([key]) => count[key] > 0 && <span className={key} key={key} style={{ flexGrow: count[key] }} />)}
          </div>
          <dl>
            {texts.map(([key, text]) => (
              <div key={key}>
                <dt>
                  <span className={`swatch ${key}`} />
                  {text}
                </dt>
                <dd>{count[key]}</dd>
              </div>
            ))}
          </dl>
        </div>
      ))}
      <SelectionNotes data={data} />
    </div>
  );
}
