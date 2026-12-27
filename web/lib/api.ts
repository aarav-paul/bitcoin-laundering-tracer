const API = (process.env.API_URL ?? "http://localhost:8010").replace(/\/$/, "");

export type Period = {
  step: number; known_illicit: number; caught: number; missed: number;
  limit: number; alarm: boolean; stale: boolean;
};
export type Transaction = {
  tx_id: number; step: number; label: "illicit" | "licit" | "unknown";
  total_btc: number; fee_btc: number; size_bytes: number;
  sending_wallets: number; receiving_wallets: number; links_in: number; links_out: number;
  one_to_one: boolean; score: number; rank: number; alert: boolean;
  sender_earlier_txs: number | null;
};
export type Reason = {
  position: number; role: string; topic: string; readable: boolean; contribution: number; text: string;
};
export type TrailNode = Transaction & { position: number; hidden_in: number; hidden_out: number };
export type Link = { source: number; target: number };
export type Flow = { start: number; nodes: TrailNode[]; links: Link[] };
export type Case = { transaction: Transaction; period: Period; reasons: Reason[] };

/** Fetch from the backend. Returns null when it has nothing at that address. */
async function get<T>(path: string): Promise<T | null> {
  const answer = await fetch(API + path, { signal: AbortSignal.timeout(8000) });
  if (answer.status === 404 || answer.status === 422) return null;
  if (!answer.ok) throw new Error(`The backend answered ${answer.status} for ${path}`);
  return answer.json();
}

export const getAbout = () => get<{ made_up: boolean }>("/api/about");
export const getPeriods = async () => (await get<Period[]>("/api/periods")) ?? [];
export const getAlerts = async (step: number) =>
  (await get<{ alerts: Transaction[] }>(`/api/alerts?step=${step}&limit=100`))?.alerts ?? [];
export const getCase = (tx: number) => get<Case>(`/api/transactions/${tx}`);
export const getFlow = (tx: number) => get<Flow>(`/api/transactions/${tx}/flow`);
