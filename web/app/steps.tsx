import Link from "next/link";
import type { Period } from "../lib/api.ts";

const found = (p: Period) => `flagged ${p.caught} of ${p.known_illicit} known illicit transactions`;

/** One bar for each step, showing how much known illicit activity the model flagged. */
export function Steps({ periods, selected }: { periods: Period[]; selected: number }) {
  const firstStale = periods.findIndex((p) => p.stale);
  return (
    <nav className="steps" aria-label="Time steps">
      <h2>Share of known illicit transactions the model flagged, by time step</h2>
      <div className="plot">
        <div className="axis" aria-hidden><span>100%</span><span>50%</span><span>0%</span></div>
        <ol style={{ gridTemplateColumns: `repeat(${periods.length}, 1fr)` }}>
          {periods.map((p) => (
            <li key={p.step} className={p.stale ? "stale" : undefined}>
              <Link href={`/?step=${p.step}`} scroll={false} aria-current={p.step === selected ? "true" : undefined}
                aria-label={`Step ${p.step}: ${found(p)}${p.stale ? ", model out of date" : ""}`}>
                <span className="column"><span className="bar" style={{ height: `${(100 * p.caught) / p.known_illicit}%` }} /></span>
                <span className="tick">{p.step}</span>
                <span className="tip" aria-hidden><strong>{p.caught} of {p.known_illicit}</strong> flagged</span>
              </Link>
            </li>
          ))}
          {firstStale >= 0 && (
            <li className="stale-label" aria-hidden style={{ gridColumn: `${firstStale + 1} / -1` }}>Model out of date</li>
          )}
        </ol>
      </div>
    </nav>
  );
}

export function Reliability({ period: p }: { period: Period }) {
  if (!p.stale) {
    return (
      <p className="status good"><span aria-hidden>✓</span>
        <span><strong>Step {p.step}: the model was still working.</strong> It {found(p)}.</span></p>
    );
  }
  return (
    <p className="status bad" role="status"><span aria-hidden>!</span>
      <span><strong>Step {p.step}: don&rsquo;t rely on these alerts.</strong> The model {found(p)}.
        A dark market shut down at step 43, and the alarm has marked the model out of date since then.
        In real use, that warning would only come once cases were confirmed.</span></p>
  );
}
