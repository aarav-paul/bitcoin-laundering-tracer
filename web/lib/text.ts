import type { Reason } from "./api.ts";

/** Show an amount to four meaningful digits, without scientific notation. */
export const btc = (amount: number) =>
  `${amount.toLocaleString("en-US", { maximumSignificantDigits: 4 })} BTC`;

/** Never round a score up to a certain-looking 1.000. */
export const score = (value: number) => (value > 0.999 ? ">0.999" : value.toFixed(3));

export const count = (n: number, thing: string) =>
  `${n.toLocaleString("en-US")} ${thing}${n === 1 ? "" : "s"}`;

/** Combine all anonymized topics into one total, because none of them can be explained. */
export function summarize(reasons: Reason[], keep: number) {
  const readable = reasons.filter((r) => r.readable);
  const hidden = reasons.filter((r) => !r.readable);
  return {
    shown: readable.slice(0, keep),
    rest: readable.slice(keep),
    hidden: hidden.reduce((sum, r) => sum + r.contribution, 0),
  };
}

/** Read a positive whole number from the address bar, or return null. */
export function wholeNumber(value: string | string[] | undefined): number | null {
  return typeof value === "string" && /^\d{1,10}$/.test(value) ? Number(value) : null;
}
