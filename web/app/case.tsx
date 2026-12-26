import type { Case, Flow, Reason, Transaction } from "../lib/api.ts";
import { btc, count, score, summarize } from "../lib/text.ts";
import { Trail } from "./trail.tsx";

const LABELS = {
  illicit: "The dataset lists this transaction as illicit.",
  licit: "The dataset lists this transaction as licit, so this alert would be a false alarm.",
  unknown: "The dataset has no label for this transaction, so nobody can say whether the alert is right.",
};

function summary(t: Transaction, madeUp: boolean) {
  // The 4% is measured on steps 1-34, before any of the alerts shown (docs/alert-results.md).
  if (t.one_to_one) {
    const shape = "One wallet sent everything to one other wallet, with no change returned.";
    return madeUp ? shape : `${shape} Only about 4% of earlier licit transactions did that, and it is the pattern the model flags most.`;
  }
  return `${count(t.sending_wallets, "wallet")} paid ${count(t.receiving_wallets, "wallet")}.`;
}

export function CaseView({ found: { transaction: t, reasons }, flow, madeUp }: { found: Case; flow: Flow; madeUp: boolean }) {
  return (
    <article>
      <h2>Transaction {t.tx_id}</h2>
      <p className="lead">{summary(t, madeUp)}</p>
      <dl className="facts">
        <div><dt>Amount</dt><dd>{btc(t.total_btc)}</dd></div>
        <div><dt>Fee</dt><dd>{btc(t.fee_btc)}</dd></div>
        <div><dt>Model score</dt><dd>{score(t.score)}</dd></div>
        <div><dt>Rank in step {t.step}</dt><dd>{t.rank.toLocaleString("en-US")}</dd></div>
      </dl>
      {t.sender_earlier_txs === 0 && <p>The sending wallets don&rsquo;t appear as senders in any earlier step.</p>}

      <h3>Money trail</h3>
      <p className="note">Money moves left to right. Each box is a transaction and its total amount. The data
        doesn&rsquo;t say how much moved along each link. Select a box to open it.</p>
      <Trail key={t.tx_id} flow={flow} />

      <h3>Why it was flagged</h3>
      {reasons.length ? <Evidence reasons={reasons} /> : (
        <p>This transaction isn&rsquo;t among its step&rsquo;s top 100, so it was not flagged for review.</p>
      )}

      <details key={`answer-${t.tx_id}`} className="answer">
        <summary>Check the answer</summary>
        <p>{LABELS[t.label]}</p>
      </details>
    </article>
  );
}

function Evidence({ reasons }: { reasons: Reason[] }) {
  const { shown, rest, hidden } = summarize(reasons, 4);
  const largest = Math.max(Math.abs(hidden), ...reasons.filter((r) => r.readable).map((r) => Math.abs(r.contribution)));
  return (
    <>
      <p className="legend"><span><i className="up" />Raised the score</span><span><i className="down" />Lowered it</span><span>Longer bars mattered more</span></p>
      <ul className="evidence">
        <Row text="Anonymized features, combined. The dataset's authors didn't say what they measure, so they can't be explained."
          size={hidden} largest={largest} />
        {shown.map((r) => <Row key={r.position} text={r.text} size={r.contribution} largest={largest} />)}
      </ul>
      {rest.length > 0 && <details>
        <summary>Show {rest.length} smaller reasons</summary>
        <ul className="evidence">
          {rest.map((r) => <Row key={r.position} text={r.text} size={r.contribution} largest={largest} />)}
        </ul>
      </details>}
    </>
  );
}

function Row({ text, size, largest }: { text: string; size: number; largest: number }) {
  return (
    <li>
      <span className="push">
        <span className={size > 0 ? "up" : "down"} style={{ width: `${(100 * Math.abs(size)) / largest}%` }} />
      </span>
      <span className="amount">{size > 0 ? "+" : "−"}{Math.abs(size).toFixed(2)}</span>
      <span>{text}</span>
    </li>
  );
}
