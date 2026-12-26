"use client";

import Link from "next/link";
import { useEffect, useRef } from "react";
import type { Transaction } from "../lib/api.ts";
import { btc, count, score } from "../lib/text.ts";

export function Queue({ step, alerts, selected }: { step: number; alerts: Transaction[]; selected?: number }) {
  const list = useRef<HTMLOListElement>(null);

  // Keep the open alert visible in the list, without moving the page itself.
  useEffect(() => {
    const row = list.current?.querySelector("[aria-current]")?.getBoundingClientRect();
    const view = list.current?.getBoundingClientRect();
    if (row && view && (row.top < view.top || row.bottom > view.bottom)) {
      list.current!.scrollTop += row.top - view.top - (view.height - row.height) / 2;
    }
  }, [selected]);

  return (
    <section className="queue" aria-label="Alerts">
      <h2>Top {alerts.length} alerts in step {step}</h2>
      <ol key={step} ref={list}>
        {alerts.map((a) => (
          <li key={a.tx_id}>
            <Link href={`/?tx=${a.tx_id}`} scroll={false} prefetch={false} aria-current={a.tx_id === selected ? "true" : undefined}>
              <span className="rank">{a.rank}</span>
              <span><strong>{btc(a.total_btc)}</strong>
                <small>{count(a.sending_wallets, "wallet")} → {count(a.receiving_wallets, "wallet")}</small></span>
              <span className="score">{score(a.score)}</span>
            </Link>
          </li>
        ))}
      </ol>
    </section>
  );
}
