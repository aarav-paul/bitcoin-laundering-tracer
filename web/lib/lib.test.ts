import assert from "node:assert/strict";
import { test } from "node:test";
import type { Flow, Reason, TrailNode } from "./api.ts";
import { btc, count, score, summarize, wholeNumber } from "./text.ts";
import { BOX, placeTrail } from "./trail.ts";

const node = (tx_id: number, position: number) => ({ tx_id, position, rank: tx_id }) as TrailNode;
const flow: Flow = {
  start: 1,
  nodes: [node(1, 0), node(2, -1), node(3, -1), node(4, 1), node(5, -2), node(6, -2)],
  links: [{ source: 2, target: 1 }, { source: 3, target: 1 }, { source: 1, target: 4 },
    { source: 6, target: 2 }, { source: 5, target: 3 }],
};

test("money runs left to right", () => {
  const at = new Map(placeTrail(flow).nodes.map((n) => [n.tx_id, n]));
  for (const { source, target } of flow.links) assert.ok(at.get(source)!.x < at.get(target)!.x);
});

test("boxes never overlap and stay inside the drawing", () => {
  const { nodes, width, height } = placeTrail(flow);
  for (const a of nodes) {
    assert.ok(a.x >= 0 && a.y >= 0 && a.x + BOX.width <= width && a.y + BOX.height <= height);
    for (const b of nodes) {
      if (a !== b && a.x === b.x) assert.ok(Math.abs(a.y - b.y) >= BOX.height);
    }
  }
});

test("each column lines up with what it pays, so links don't cross", () => {
  const at = new Map(placeTrail(flow).nodes.map((n) => [n.tx_id, n]));
  assert.equal(at.get(6)!.y, at.get(2)!.y);
  assert.equal(at.get(5)!.y, at.get(3)!.y);
});

test("a trail with one transaction still works", () => {
  const got = placeTrail({ start: 1, nodes: [node(1, 0)], links: [] });
  assert.deepEqual([got.width, got.height], [BOX.width, BOX.height]);
});

test("numbers read well", () => {
  assert.equal(btc(0.00029488), "0.0002949 BTC");
  assert.equal(btc(11391.86), "11,390 BTC");
  assert.equal(score(0.99996), ">0.999");
  assert.equal(score(0.5), "0.500");
  assert.equal(count(1, "wallet"), "1 wallet");
});

test("anonymized reasons are combined and nothing is dropped", () => {
  const reason = (readable: boolean, contribution: number) => ({ readable, contribution }) as Reason;
  const got = summarize([reason(false, 3), reason(true, 2), reason(false, -1), reason(true, 0.5)], 1);
  assert.equal(got.hidden, 2);
  assert.deepEqual([got.shown.length, got.rest.length], [1, 1]);
});

test("junk in the address bar is ignored", () => {
  assert.equal(wholeNumber("42"), 42);
  for (const bad of [undefined, "", "-1", "4.2", "1;DROP", ["1", "2"]]) assert.equal(wholeNumber(bad), null);
});
