"use client";

import Link from "next/link";
import { useEffect, useRef } from "react";
import type { Flow } from "../lib/api.ts";
import { btc } from "../lib/text.ts";
import { BOX, placeTrail } from "../lib/trail.ts";

const hidden = (n: number, where: string) => (n ? `+${n} more ${where}` : null);

export function Trail({ flow }: { flow: Flow }) {
  const { nodes, paths, width, height } = placeTrail(flow);
  const box = useRef<HTMLDivElement>(null);
  const start = nodes.find((n) => n.tx_id === flow.start)!;

  // On a narrow screen the trail scrolls sideways, so begin at this transaction.
  useEffect(() => {
    const view = box.current;
    if (view) view.scrollLeft = start.x + BOX.width / 2 - view.clientWidth / 2;
  }, [start.x]);

  return (
    <div className="trail" ref={box} tabIndex={0} role="group" aria-label="Money trail">
      <div style={{ width, height }}>
        <svg width={width} height={height} aria-hidden>
          <defs>
            <marker id="arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto">
              <path d="M0,0 L8,4 L0,8 z" />
            </marker>
          </defs>
          {paths.map((p) => <path key={p.key} d={p.d} markerEnd="url(#arrow)" />)}
        </svg>
        {nodes.map((n) => {
          const isStart = n.tx_id === flow.start;
          const more = [hidden(n.hidden_in, "in"), hidden(n.hidden_out, "out")].filter(Boolean).join(", ");
          return (
            <Link key={n.tx_id} href={`/?tx=${n.tx_id}`} scroll={false} prefetch={false}
              className={isStart ? "box start" : "box"} aria-current={isStart ? "true" : undefined}
              style={{ left: n.x, top: n.y, width: BOX.width, height: BOX.height }}>
              <strong>{btc(n.total_btc)}</strong>
              <small>{isStart ? "This transaction" : n.tx_id}</small>
              <small>{more || (n.alert ? `Alert, rank ${n.rank}` : "Not flagged")}</small>
            </Link>
          );
        })}
      </div>
    </div>
  );
}
