// Gathers every figure the page shows from the repository's own result files into data/report.json, so
// nothing on the page is typed in by hand. scripts/check-figures.mjs then compares it with the README.
//   node scripts/load-data.mjs (runs before every build)
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const site = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const root = path.resolve(site, "..");
const at = (p) => path.join(root, p);
const json = (p) => JSON.parse(readFileSync(at(p), "utf8"));
const jsonl = (p) => readFileSync(at(p), "utf8").trim().split("\n").map((l) => JSON.parse(l));
const optional = (p) => (existsSync(at(p)) ? json(p) : null);
const round = (x, d = 1) => (x === null || x === undefined ? null : Number(x.toFixed(d)));

/* HNSW against hnswlib: QPS at each recall level, per dataset and M */
const run3 = json("results/hnsw_repro/run3/summary.json");
const repro = run3.settings.map((s) => ({
  dataset: s.dataset,
  m: s.M,
  minRatio: s.min_ratio,
  minAt: s.min_ratio_at_recall,
  medianRatio: s.median_ratio,
  buildSeconds: s.build_seconds,
  points: s.ratios.map((r) => [r.recall, round(r.lodestone_qps), round(r.hnswlib_qps)]),
}));

/* Filtered search: QPS at recall 0.95 by workload and selectivity */
// Not rounded here: the page rounds once, as the write-ups do.
const cellsOf = (summary) =>
  summary.cells.map((c) => ({
    dataset: c.dataset,
    workload: c.workload,
    level: c.level,
    planner: c.methods.planner?.qps["0.95"] ?? null,
    hnswlib: c.methods.hnswlib?.qps["0.95"] ?? null,
    plannerBest: c.methods.planner?.best_recall ?? null,
    hnswlibBest: c.methods.hnswlib?.best_recall ?? null,
  }));
const test2 = json("results/filtered/test2/summary.json");
const cells = cellsOf(test2);
const synthetic = cells.filter((c) => c.dataset !== "yfcc-1m");
const filtered = {
  headline: test2.headline.map((h) => ({
    workload: h.workload,
    level: h.level,
    planner: h.planner["qps_at_0.95"],
    hnswlib: h.hnswlib["qps_at_0.95"],
    plannerBest: h.planner.best_recall,
    hnswlibBest: h.hnswlib.best_recall,
  })),
  settings: synthetic.length,
  plannerReaches: synthetic.filter((c) => c.planner !== null).length,
  hnswlibReaches: synthetic.filter((c) => c.hnswlib !== null).length,
  slower: test2.criterion_2_against_hnswlib.failures.length,
  cells,
};
const arxivSummary = optional("results/filtered/arxiv/summary.json");
// How many queries each arXiv setting had: rare categories have few. Its hnswlib gaps are settings where the first
// point already took longer than a pass may, not settings that were tried to the end (D-071).
const arxivPoints = arxivSummary && jsonl("results/filtered/arxiv/arxiv-1m.jsonl");
const arxiv = arxivSummary && {
  cells: cellsOf(arxivSummary).map((c) => ({
    ...c,
    queries: arxivPoints.find((p) => p.workload === c.workload && p.level === c.level).queries,
  })),
};

/* Retrieval quality on BEIR: exact search, then each approximation */
const BEIR = ["scifact", "nfcorpus", "trec-covid"];
const gain = (g) => ({ delta: g.delta, low: g.ci_low, high: g.ci_high });
const e2e = (tag) =>
  BEIR.map((d) => {
    const f = optional(`results/e2e/${tag}/${d}-filtered.json`);
    const p = optional(`results/e2e/${tag}/${d}-pq.json`);
    if (!f || !p) return null;
    return {
      dataset: d,
      queries: p.queries,
      exact: p.exact["ndcg@10"],
      fullBytes: p.full_index_bytes_per_doc,
      filtered: f.rows.map((r) => ({
        s: r.selectivity,
        allowed: r.allowed,
        exact: r.exact["ndcg@10"],
        planner: gain(r.planner["ndcg@10"]),
        navigate: gain(r.navigate["ndcg@10"]),
        traverse: gain(r.traverse["ndcg@10"]),
      })),
      pq: p.rows.map((r) => ({ m: r.m, rerank: r.rerank, bytes: r.search_bytes_per_doc, ann: r["ann_recall@100"], ndcg: gain(r["ndcg@10"]) })),
    };
  }).filter(Boolean);

/* The fine-tune's verdict */
const v = json("results/finetune/verdict.json");
const j = json("results/finetune/judged.json");
const finetune = {
  pass: v.pass,
  datasets: Object.entries(v.datasets).map(([dataset, r]) => ({
    dataset,
    queries: r.queries,
    base: r["ndcg@10"].mean_a,
    ft: r["ndcg@10"].mean_b,
    ndcg: gain(r["ndcg@10"]),
    recall: gain(r["recall@100"]),
    outcome: "pass" in r ? (r.pass ? "pass" : "fail") : r.regression ? "regression" : "no regression",
  })),
  judged: { base: j["judged@10"].base, ft: j["judged@10"].ft, condensed: gain(j["condensed_ndcg@10"]) },
};

/* Product quantization against IVF-PQ: the fastest setting of each size at a few recall levels */
const pq = optional("results/pq/run1/summary.json");

/* The trial registry */
const trials = jsonl("registry/trials.jsonl");
const studies = new Map();
for (const t of trials) {
  const name = t.config.study ?? "other";
  const s = studies.get(name) ?? { study: name, trials: 0, first: t.recorded_at.slice(0, 10), last: "" };
  s.trials += 1;
  s.last = t.recorded_at.slice(0, 10);
  studies.set(name, s);
}
const registry = {
  trials: trials.length,
  head: trials.at(-1).hash,
  seq: trials.at(-1).seq,
  studies: [...studies.values()],
};

const demoMeta = path.join(site, "public", "demo", "meta.json");
const demo = existsSync(demoMeta) ? demoOf(JSON.parse(readFileSync(demoMeta, "utf8"))) : null;

/** The demo's size, its first query, and where some subjects lie on its map (the middle of a category's papers). */
function demoOf(meta) {
  const COLS = 125; // python/lodestone/demo_map.py
  const map = readFileSync(path.join(site, "public", "demo", "map.bin"));
  const cell = new Map(Array.from({ length: meta.papers }, (_, c) => [map.readUInt16LE(2 * c), c]));
  const middle = (xs) => xs.sort((a, b) => a - b)[xs.length >> 1];
  // a phone has room for the first three
  const subjects = {
    "cs.CV": "Computer vision",
    "math.AG": "Algebraic geometry",
    "astro-ph.GA": "Galaxies",
    "quant-ph": "Quantum physics",
    "gr-qc": "Gravity",
    "cs.CL": "Language",
    "cond-mat.mtrl-sci": "Materials",
    "math.PR": "Probability",
    "cs.CR": "Security",
    "hep-ex": "Particle physics",
  };
  const regions = Object.entries(subjects).map(([category, name]) => {
    const label = meta.names.indexOf(category);
    const cells = [];
    for (let p = 0; p < meta.papers; p++) if (meta.labels.slice(meta.offsets[p], meta.offsets[p + 1]).includes(label)) cells.push(cell.get(p));
    return { name, i: middle(cells.map((c) => c % COLS)), j: middle(cells.map((c) => Math.floor(c / COLS))) };
  });
  const first = meta.queries[0];
  return { papers: meta.papers, dim: meta.dim, query: first.title, category: meta.names[first.label], regions };
}

mkdirSync(path.join(site, "data"), { recursive: true });
writeFileSync(
  path.join(site, "data", "report.json"),
  `${JSON.stringify({ repro, filtered, arxiv, beir: { base: e2e("base"), ft: e2e("ft") }, finetune, pq, registry, demo })}\n`,
);
console.log(`data/report.json: ${repro.length} HNSW settings, ${cells.length} filtered cells, ${trials.length} trials`);
