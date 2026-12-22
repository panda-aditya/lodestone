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
const { repro, filtered, beir, finetune, demo } = JSON.parse(readFileSync(path.join(site, "data", "report.json"), "utf8"));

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
