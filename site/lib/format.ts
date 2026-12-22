// Figures as the page prints them.

const NAMES: Record<string, string> = {
  "sift-128-euclidean": "SIFT-128",
  "glove-100-angular": "GloVe-100",
  "yfcc-1m": "YFCC-1M",
  "arxiv-1m": "arXiv-1M",
  scifact: "SciFact",
  nfcorpus: "NFCorpus",
  "trec-covid": "TREC-COVID",
};

const WORKLOADS: Record<string, string> = {
  "label-rand": "Random labels",
  "label-pos": "Labels near the query",
  "label-neg": "Labels far from the query",
  "range-rand": "Random ranges",
  "range-pos": "Ranges near the query",
  "range-neg": "Ranges far from the query",
  mixed: "Label and range",
  tags: "Real tags",
  "cat-own": "The query paper’s own category",
  "cat-rand": "A random category",
  "date-own": "Dates around the query paper’s",
  "date-rand": "Random date windows",
};

export const datasetName = (id: string) => NAMES[id] ?? id;
export const workloadName = (id: string) => WORKLOADS[id] ?? id;

/** 10894.7 -> "10,895"; 1.13 -> "1.1" */
export function qps(x: number): string {
  return x < 10 ? x.toFixed(1) : Math.round(x).toLocaleString("en-US");
}

/** An axis label: 10000 -> "10k" */
export const short = (x: number): string => (x >= 1000 ? `${x / 1000}k` : String(x));

/** 0.0649 -> "+0.0649"; -0.0691 -> "−0.0691" */
export function signed(x: number, digits = 4): string {
  const s = Math.abs(x).toFixed(digits);
  return `${x < 0 && Number(s) !== 0 ? "−" : "+"}${s}`;
}

/** 0.001 -> "0.1%"; 0.5 -> "50%" */
export function share(x: number): string {
  return `${Number((x * 100).toPrecision(3))}%`;
}

/** 20443 -> "2025-12-21" */
export function isoDay(days: number): string {
  return new Date(days * 86_400_000).toISOString().slice(0, 10);
}
