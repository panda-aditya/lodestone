// Axis scales for the charts.

export type Scale = { at: (v: number) => number; ticks: number[] };

/** Maps [lo, hi] onto [from, to], evenly or by powers of ten. */
export function scale(lo: number, hi: number, from: number, to: number, log: boolean, ticks: number[]): Scale {
  const f = log ? Math.log10 : (v: number) => v;
  const [a, b] = [f(lo), f(hi)];
  return { at: (v) => from + ((f(v) - a) / (b - a || 1)) * (to - from), ticks };
}

/** The powers of ten that enclose the values, and those between. */
export function decades(values: number[]): number[] {
  const lo = Math.floor(Math.log10(Math.min(...values)));
  const hi = Math.max(lo + 1, Math.ceil(Math.log10(Math.max(...values))));
  return Array.from({ length: hi - lo + 1 }, (_, i) => 10 ** (lo + i));
}
