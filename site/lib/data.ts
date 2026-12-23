// data/report.json as scripts/load-data.mjs writes it.
import raw from "@/data/report.json";
import type { Region } from "@/lib/pins/shapes";

export type Gain = { delta: number; low: number; high: number };
export type Repro = {
  dataset: string;
  m: number;
  minRatio: number;
  minAt: number;
  medianRatio: number;
  buildSeconds: { lodestone: number; hnswlib: number };
  points: [number, number, number][];
};
export type Cell = {
  dataset: string;
  workload: string;
  level: number;
  planner: number | null;
  hnswlib: number | null;
  plannerBest: number | null;
  hnswlibBest: number | null;
};
export type Beir = {
  dataset: string;
  queries: number;
  exact: number;
  fullBytes: number;
  filtered: { s: number; allowed: number; exact: number; planner: Gain; navigate: Gain; traverse: Gain }[];
  pq: { m: number; rerank: number; bytes: number; ann: number; ndcg: Gain }[];
};
export type PqFamily = {
  dataset: string;
  family: string;
  method: "hnsw" | "hnsw-pq" | "ivf-pq" | "ivf-pq-refine";
  m: number | null;
  rerank: boolean;
  search_bytes_per_vector: number;
  rerank_bytes_per_vector: number;
  best_recall: number;
  front: [number, number, number][];
  qps_at: Record<string, number | null>;
};
export type Report = {
  repro: Repro[];
  filtered: {
    headline: Omit<Cell, "dataset">[];
    settings: number;
    plannerReaches: number;
    hnswlibReaches: number;
    slower: number;
    cells: Cell[];
  };
  arxiv: { cells: (Cell & { queries: number })[] } | null;
  beir: { base: Beir[]; ft: Beir[] };
  finetune: {
    pass: boolean;
    datasets: { dataset: string; queries: number; base: number; ft: number; ndcg: Gain; recall: Gain; outcome: string }[];
    judged: { base: number; ft: number; condensed: Gain };
  };
  pq: { levels: number[]; families: PqFamily[] } | null;
  registry: { trials: number; head: string; seq: number; studies: { study: string; trials: number; first: string; last: string }[] };
  demo: { papers: number; dim: number; query: string; category: string; regions: Region[] } | null;
};

export const report = raw as unknown as Report;
