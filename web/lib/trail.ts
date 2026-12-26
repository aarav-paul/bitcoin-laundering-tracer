import type { Flow, TrailNode } from "./api.ts";

export const BOX = { width: 164, height: 66 };
const GAP = { x: 44, y: 14 };

export type Placed = TrailNode & { x: number; y: number };

/**
 * Place transactions in columns: money comes in from the left and leaves to the right.
 * Working outwards from the start, each column is sorted to sit beside what it links to.
 */
export function placeTrail(flow: Flow) {
  const columns = new Map<number, TrailNode[]>();
  for (const node of flow.nodes) {
    columns.set(node.position, [...(columns.get(node.position) ?? []), node]);
  }
  const first = Math.min(...columns.keys());
  const last = Math.max(...columns.keys());
  const tallest = Math.max(...[...columns.values()].map((c) => c.length));
  const height = tallest * (BOX.height + GAP.y) - GAP.y;

  const placed = new Map<number, Placed>();
  const outwards = [...columns.keys()].sort((a, b) => Math.abs(a) - Math.abs(b));
  for (const position of outwards) {
    const beside = (node: TrailNode) => {
      const ys = flow.links
        .filter((l) => l.source === node.tx_id || l.target === node.tx_id)
        .map((l) => placed.get(l.source === node.tx_id ? l.target : l.source)?.y)
        .filter((y) => y !== undefined);
      return ys.length ? ys.reduce((a, b) => a + b, 0) / ys.length : 0;
    };
    const nodes = [...columns.get(position)!].sort((a, b) => beside(a) - beside(b) || a.rank - b.rank);
    const top = (height - nodes.length * (BOX.height + GAP.y) + GAP.y) / 2;
    nodes.forEach((node, row) => placed.set(node.tx_id, {
      ...node,
      x: (position - first) * (BOX.width + GAP.x),
      y: top + row * (BOX.height + GAP.y),
    }));
  }

  const paths = flow.links.map(({ source, target }) => {
    const from = placed.get(source)!;
    const to = placed.get(target)!;
    const [x1, y1] = [from.x + BOX.width, from.y + BOX.height / 2];
    const [x2, y2] = [to.x - 3, to.y + BOX.height / 2];
    const bend = Math.max(20, Math.abs(x2 - x1) / 2);
    return { key: `${source}-${target}`, d: `M${x1},${y1} C${x1 + bend},${y1} ${x2 - bend},${y2} ${x2},${y2}` };
  });
  return {
    nodes: [...placed.values()].sort((a, b) => a.x - b.x || a.y - b.y),
    paths, height, width: (last - first + 1) * (BOX.width + GAP.x) - GAP.x,
  };
}
