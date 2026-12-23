// Fails if the page and the README tell different stories. The page's figures come straight from the result
// files (scripts/load-data.mjs); this rebuilds the README's own rows and sentences from the same data and looks
// for them word for word, so a figure can't change in one place only.
//   npm run check-figures
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";

const site = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const root = path.resolve(site, "..");
const read = (p) => readFileSync(path.join(root, p), "utf8");
const readme = read("README.md");
const { repro, filtered, arxiv, beir, finetune, pq, demo } = JSON.parse(readFileSync(path.join(site, "data", "report.json"), "utf8"));

const failures = [];
let checked = 0;
function expect(needle, what, text = readme, where = "README.md") {
  checked++;
  if (!text.includes(needle)) failures.push(`${what}: ${where} has no "${needle}"`);
}
function equal(a, b, what) {
  checked++;
  if (a !== b) failures.push(`${what}: ${JSON.stringify(a)}, expected ${JSON.stringify(b)}`);
}
const n = (x) => Math.round(x).toLocaleString("en-US");
const signed = (x, d = 4) => `${x < 0 && Number(Math.abs(x).toFixed(d)) !== 0 ? "−" : "+"}${Math.abs(x).toFixed(d)}`;
const interval = (g) => `${signed(g.delta)} [${signed(g.low)}, ${signed(g.high)}]`;
const NAME = { "sift-128-euclidean": "SIFT", "glove-100-angular": "GloVe", scifact: "SciFact", nfcorpus: "NFCorpus", "trec-covid": "TREC-COVID" };

/* HNSW against hnswlib */
const low = repro.reduce((a, b) => (b.minRatio < a.minRatio ? b : a));
expect(`is ${low.minRatio.toFixed(3)}, on ${NAME[low.dataset]} M ${low.m} at recall ${low.minAt.toFixed(2)}`, "lowest ratio");
const medians = repro.map((r) => r.medianRatio);
expect(`runs from ${Math.min(...medians).toFixed(3)} to ${Math.max(...medians).toFixed(3)}`, "median ratios");
const s32 = repro.find((r) => r.m === 32 && r.dataset.startsWith("sift")).buildSeconds;
expect(`${n(s32.lodestone)} s against ${n(s32.hnswlib)} s on SIFT M 32`, "build time");

/* Filtered search */
const FILTER = { "label-rand": "random labels", "label-neg": "labels far from the query" };
for (const h of filtered.headline) {
  const theirs = h.hnswlib === null ? "never reaches 0.95" : n(h.hnswlib);
  expect(
    `| ${FILTER[h.workload]}, ${Number((h.level * 100).toPrecision(3))}% pass | ${n(h.planner)} | ${theirs} | ${h.plannerBest.toFixed(3)} / ${h.hnswlibBest.toFixed(3)} |`,
    `headline ${h.workload} ${h.level}`,
  );
}
equal(filtered.plannerReaches, filtered.settings, "coverage: settings the planner reaches");
expect(`Each planner reaches 0.95 at all ${filtered.settings} settings`, "coverage");
expect(`hnswlib's callback misses it at ${filtered.settings - filtered.hnswlibReaches} settings in the second run`, "hnswlib coverage");
expect(`v2 fails at ${filtered.slower} of ${filtered.hnswlibReaches} settings`, "speed criterion");
const missed = filtered.cells.filter((c) => c.dataset !== "yfcc-1m" && c.hnswlib === null);
equal(missed.every((c) => c.workload === "label-neg"), true, "every setting hnswlib misses has labels far from the query");

/* Filtered search on arXiv: every row of its write-up, the README's table and both counts */
if (arxiv) {
  const writeUp = read("results/filtered/README.md").split("\n").filter((l) => /^\| `(cat|date)-/.test(l));
  const q = (x) => (x === null ? "stopped" : x < 10 ? x.toFixed(1) : n(x));
  equal(writeUp.length, arxiv.cells.length, "arXiv settings in results/filtered/README.md");
  for (const c of arxiv.cells) {
    const level = c.level < 0.0001 ? c.level.toFixed(5) : String(c.level);
    const row = writeUp.find((l) => l.startsWith(`| \`${c.workload}\` | ${level} | ${n(c.queries)} |`)) ?? "";
    expect(`| ${q(c.planner)} | ${q(c.hnswlib)} |`, `arXiv ${c.workload} ${level}`, row, "its row in results/filtered/README.md");
    expect(`| ${c.plannerBest.toFixed(3)} / ${c.hnswlibBest.toFixed(3)} |`, `arXiv ${c.workload} ${level}`, row, "its row in results/filtered/README.md");
  }
  const KIND = { "cat-own": "the paper's own category", "cat-rand": "a random category", "date-own": "dates around the paper's own" };
  for (const [w, level] of [["cat-own", 0.02], ["cat-own", 0.002], ["cat-rand", 0.05], ["cat-rand", 0.002], ["date-own", 0.2], ["date-own", 0.01]]) {
    const c = arxiv.cells.find((x) => x.workload === w && x.level === level);
    expect(`| ${KIND[w]} | ${Number((level * 100).toPrecision(3))}% | ${q(c.planner)} | ${q(c.hnswlib)} |`, `arXiv ${w} ${level}`);
  }
  const both = arxiv.cells.filter((c) => c.hnswlib !== null);
  equal(arxiv.cells.every((c) => c.planner !== null), true, "Lodestone reaches 0.95 at every arXiv setting");
  expect(`at all ${arxiv.cells.length} settings and is faster than hnswlib at ${both.filter((c) => c.planner > c.hnswlib).length} of the ${both.length}`, "arXiv counts");
}

/* Fine-tune: README and its own write-up */
const ftReadme = read("results/finetune/README.md");
equal(finetune.pass, false, "the page says the fine-tune did not pass");
equal(finetune.datasets.filter((d) => d.outcome === "pass").length, 1, "the page says it cleared one test set");
for (const d of finetune.datasets) {
  const row = `${d.queries} | ${d.base.toFixed(4)} | ${d.ft.toFixed(4)} | ${interval(d.ndcg)}`;
  expect(row, `fine-tune ${d.dataset}`);
  expect(`${row} | ${interval(d.recall)} | ${d.outcome} |`, `fine-tune ${d.dataset}`, ftReadme, "results/finetune/README.md");
}
expect(`| ${finetune.judged.base.toFixed(3)} | ${finetune.judged.ft.toFixed(3)} |`, "judged share", ftReadme, "results/finetune/README.md");
expect(interval(finetune.judged.condensed), "judged documents only", ftReadme, "results/finetune/README.md");

/* The end-to-end loop */
const e2e = read("results/e2e/README.md");
for (const b of beir.base) {
  for (const m of new Set(b.pq.map((r) => r.m))) {
    const [codes, rerank] = [b.pq.find((r) => r.m === m && !r.rerank), b.pq.find((r) => r.m === m && r.rerank)];
    expect(
      `| ${NAME[b.dataset]} | ${m} | ${Math.round(codes.bytes)} | ${codes.ann.toFixed(3)} | ${interval(codes.ndcg)} | ${rerank.ann.toFixed(3)} | ${interval(rerank.ndcg)} |`,
      `PQ ${b.dataset} m=${m}`, e2e, "results/e2e/README.md",
    );
  }
}
for (const r of beir.base.find((b) => b.dataset === "trec-covid").filtered) {
  expect(`| ${r.s} | ${n(r.allowed)} | ${r.exact.toFixed(4)} | ${interval(r.planner)} |`, `filtered TREC-COVID ${r.s}`, e2e, "results/e2e/README.md");
}

/* Product quantization: the README's table, every row of its own write-up, and the page's sentences */
if (pq) {
  const writeUp = read("results/pq/README.md");
  const best = (dataset, method, level) =>
    pq.families
      .filter((f) => f.dataset === dataset && f.method === method && (method === "hnsw" || f.rerank) && f.qps_at[level] !== null)
      .reduce((a, b) => (b.qps_at[level] > (a.qps_at[level] ?? 0) ? b : a), { qps_at: {} });
  const cell = (f, level) => `${n(f.search_bytes_per_vector)} B, ${n(f.qps_at[level])}${f.m ? ` (${f.m}-byte codes)` : ""}`;
  for (const [name, dataset, level] of [["SIFT-1M", "sift-128-euclidean", "0.95"], ["arXiv-1M (768-d)", "arxiv-1m", "0.95"], ["GloVe", "glove-100-angular", "0.90"]]) {
    const cells = ["hnsw", "hnsw-pq", "ivf-pq-refine"].map((m) => cell(best(dataset, m, level), level));
    expect(`| ${name}, ${level} | ${cells.join(" | ")} |`, `compression ${name}`);
  }
  const WHO = { hnsw: "Graph, full vectors", "hnsw-pq": "Lodestone graph on codes", "ivf-pq": "FAISS IVF-PQ", "ivf-pq-refine": "FAISS IVF-PQ" };
  for (const f of pq.families) {
    const speeds = ["0.80", "0.90", "0.95", "0.99"].map((l) => (f.qps_at[l] === null ? "–" : n(f.qps_at[l]))).join(" | ");
    const kind = f.m ? (f.rerank ? ", re-ranked" : ", codes only") : "";
    expect(
      `| ${WHO[f.method]}${kind} | ${f.m ?? "–"} | ${n(f.search_bytes_per_vector)} | ${f.rerank ? n(f.rerank_bytes_per_vector) : "–"} | ${speeds} | ${f.best_recall.toFixed(4)} |`,
      `compression ${f.dataset} ${f.family}`, writeUp, "results/pq/README.md",
    );
  }
  for (const level of ["0.80", "0.90", "0.95"]) {
    const [ours, theirs] = ["hnsw-pq", "ivf-pq-refine"].map((m) => best("glove-100-angular", m, level).qps_at[level] ?? 0);
    equal(theirs > ours, true, `the page says FAISS is ahead on GloVe, at ${level}`);
  }
  const share = ["0.80", "0.90", "0.95", "0.99"].flatMap((l) =>
    ["sift-128-euclidean", "glove-100-angular", "arxiv-1m"].map((d) => best(d, "hnsw-pq", l).qps_at[l] / best(d, "hnsw", l).qps_at[l]),
  ).filter(Number.isFinite);
  expect(`${Math.min(...share).toFixed(2)} to ${Math.max(...share).toFixed(2)} times the speed`, "compressed speed", writeUp, "results/pq/README.md");
}

/* The demo is the arXiv export, not a stand-in */
if (demo) {
  const meta = JSON.parse(readFileSync(path.join(site, "public", "demo", "meta.json"), "utf8"));
  equal(meta.names.includes("cs.LG"), true, "public/demo holds arXiv papers");
}

if (failures.length) {
  console.error(failures.join("\n"));
  console.error(`\n${failures.length} problems in ${checked} checks`);
  process.exit(1);
}
console.log(`all ${checked} checks pass`);
