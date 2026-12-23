import { existsSync, statSync } from "node:fs";
import path from "node:path";
import Demo from "@/components/Demo";
import { FilterField } from "@/components/Fields";
import Picker from "@/components/Picker";
import Plot, { Legend } from "@/components/Plot";
import { Block, Footer, type Section, SiteHeader, Source, Stat } from "@/components/Site";
import { type Cell, type Gain, type PqFamily, report } from "@/lib/data";
import { datasetName, qps, share, signed, workloadName } from "@/lib/format";

const { repro, filtered, arxiv, beir, finetune, pq, registry, demo } = report;

const SELECTIVITY_TICKS = [0.5, 0.1, 0.01, 0.001, 0.0001, 0.00001];
const WORKLOAD_ORDER = ["label-rand", "label-pos", "label-neg", "range-rand", "range-pos", "range-neg", "mixed", "cat-own", "cat-rand", "date-own", "date-rand"];

/** The size of what the demo downloads, in MB. */
function demoMegabytes(): string {
  const dir = path.join(process.cwd(), "public", "demo");
  const files = ["vectors.bin", "graph.bin", "queries.bin", "meta.json"].map((f) => path.join(dir, f));
  return (files.reduce((n, f) => n + (existsSync(f) ? statSync(f).size : 0), 0) / 1e6).toFixed(0);
}

function Interval({ g }: { g: Gain }) {
  return (
    <>
      {signed(g.delta)}{" "}
      <span className="text-muted">
        [{signed(g.low)}, {signed(g.high)}]
      </span>
    </>
  );
}

/** Fewer queries than this and a setting is in the table but not drawn. */
const ENOUGH = 50;
type FilterCell = Cell & { queries?: number };

function FilterPanel({ dataset, cells }: { dataset: string; cells: FilterCell[] }) {
  const byWorkload = WORKLOAD_ORDER.map((w) => [w, cells.filter((c) => c.workload === w)] as const).filter(([, rows]) => rows.length > 0);
  const timed = dataset === "arxiv-1m";
  const value = (c: Cell, who: "planner" | "hnswlib") => (c[who] === null ? (timed ? "stopped" : "never") : qps(c[who]));
  const drawn = (rows: FilterCell[]) => rows.filter((c) => (c.queries ?? ENOUGH) >= ENOUGH);
  const both = cells.filter((c) => c.planner !== null && c.hnswlib !== null);
  return (
    <div>
      <Legend ours="Lodestone's planner" theirs="hnswlib's filter callback" note="Queries per second at recall@10 0.95, one thread" />
      {timed && (
        <p className="prose mb-10">
          A million abstracts, filtered by the papers&apos; own categories and dates, with planner settings that were not fitted
          to them. Lodestone reaches recall 0.95 at all {cells.filter((c) => c.planner !== null).length} settings and is faster at{" "}
          {both.filter((c) => c.planner! > c.hnswlib!).length} of the {both.length} where hnswlib does too. hnswlib was stopped at
          the other {cells.length - both.length} by the 30-second limit on a pass, so a gap here doesn&apos;t show that it would
          never get there. Settings with fewer than {ENOUGH} queries are in the table only.
        </p>
      )}
      <div className="grid gap-x-10 gap-y-12 md:grid-cols-2">
        {byWorkload.map(([w, rows]) => (
          <figure key={w}>
            <figcaption className="mb-3 font-medium">{workloadName(w)}</figcaption>
            <Plot
              label={`Queries per second at recall 0.95 by share of vectors passing, ${datasetName(dataset)}, ${workloadName(w)}`}
              xLabel="Vectors passing"
              yLabel="queries per second"
              xFormat="share"
              yFormat="qps"
              xLog
              reversed
              xTicks={SELECTIVITY_TICKS.filter((t) => drawn(rows).some((r) => r.level <= t) && drawn(rows).some((r) => r.level >= t))}
              missing={timed ? "stopped at 30 s" : "never reaches 0.95"}
              series={[
                { name: "Lodestone", points: drawn(rows).map((r) => [r.level, r.planner]) },
                { name: "hnswlib", reference: true, points: drawn(rows).map((r) => [r.level, r.hnswlib]) },
              ]}
            />
          </figure>
        ))}
      </div>
      <details className="data mt-8">
        <summary>All {cells.length} settings as a table</summary>
        <div className="mt-3 overflow-x-auto">
          <table className="tbl min-w-[560px]">
            <thead>
              <tr>
                <th>Filter</th>
                <th className="n">Passing</th>
                {timed && <th className="n">Queries</th>}
                <th className="n">Lodestone QPS</th>
                <th className="n">hnswlib QPS</th>
              </tr>
            </thead>
            <tbody>
              {byWorkload.flatMap(([w, rows]) =>
                [...rows]
                  .sort((a, b) => b.level - a.level)
                  .map((c) => (
                    <tr key={`${w}-${c.level}`}>
                      <td>{workloadName(w)}</td>
                      <td className="n">{share(c.level)}</td>
                      {timed && <td className="n">{c.queries}</td>}
                      <td className="n">{value(c, "planner")}</td>
                      <td className="n">{value(c, "hnswlib")}</td>
                    </tr>
                  )),
              )}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  );
}

function ReproPanel({ dataset }: { dataset: string }) {
  const settings = repro.filter((r) => r.dataset === dataset).sort((a, b) => a.m - b.m);
  return (
    <div>
      <Legend ours="Lodestone" theirs="hnswlib v0.8.0" note="Queries per second, one thread" />
      <div className="grid gap-x-10 gap-y-12 md:grid-cols-2">
        {settings.map((s) => (
          <figure key={s.m}>
            <figcaption className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
              <span className="font-medium">M = {s.m}</span>
              <span className="font-data text-xs text-muted">
                lowest ratio {s.minRatio.toFixed(3)}, median {s.medianRatio.toFixed(3)}
              </span>
            </figcaption>
            <Plot
              label={`Queries per second by recall@10, ${datasetName(dataset)}, M ${s.m}`}
              xLabel="Recall@10"
              yLabel="queries per second"
              xFormat="recall"
              yFormat="qps"
              xTicks={[0.8, 0.85, 0.9, 0.95, 0.99].filter((t) => t <= s.points.at(-1)![0])}
              series={[
                { name: "Lodestone", points: s.points.map((p) => [p[0], p[1]]) },
                { name: "hnswlib", reference: true, points: s.points.map((p) => [p[0], p[2]]) },
              ]}
            />
          </figure>
        ))}
      </div>
    </div>
  );
}

/** One dataset's compressed indexes: speed by recall at each code size, then every method as a table. */
function CompressionPanel({ dataset, families }: { dataset: string; families: PqFamily[] }) {
  const sizes = [...new Set(families.map((f) => f.m).filter((m) => m !== null))].sort((a, b) => a - b);
  const of = (method: PqFamily["method"], m: number, rerank: boolean) =>
    families.find((f) => f.method === method && f.m === m && f.rerank === rerank);
  const line = (f: PqFamily | undefined) => (f?.front ?? []).map(([recall, speed]) => [recall, speed] as [number, number]);
  const pair = (m: number) => [line(of("hnsw-pq", m, true)), line(of("ivf-pq-refine", m, true))] as const;
  const ticks = (m: number) => {
    const recalls = pair(m).flat().map((p) => p[0]);
    return [0.2, 0.4, 0.6, 0.8, 0.9, 1].filter((t) => t >= Math.min(...recalls) && t <= Math.max(...recalls));
  };
  const at = (f: PqFamily, level: string) => (f.qps_at[level] === null ? "never" : qps(f.qps_at[level]!));
  return (
    <div>
      <Legend ours="Lodestone's graph on codes" theirs="FAISS IVF-PQ" note="Both re-ranked with the full vectors, one thread" />
      <div className="grid gap-x-10 gap-y-12 md:grid-cols-2">
        {sizes.map((m) => (
          <figure key={m}>
            <figcaption className="mb-3 font-medium">{m} bytes per code</figcaption>
            <Plot
              label={`Queries per second by recall@10 with ${m}-byte codes, ${datasetName(dataset)}`}
              xLabel="Recall@10"
              yLabel="queries per second"
              xFormat="recall"
              yFormat="qps"
              xTicks={ticks(m)}
              series={[
                { name: "Lodestone", points: pair(m)[0] },
                { name: "FAISS IVF-PQ", reference: true, points: pair(m)[1] },
              ]}
            />
          </figure>
        ))}
      </div>
      <details className="data mt-8">
        <summary>Every method as a table</summary>
        <div className="mt-3 overflow-x-auto">
          <table className="tbl min-w-[720px]">
            <thead>
              <tr>
                <th>Method</th>
                <th className="n">Searched, bytes per vector</th>
                <th className="n">Kept for re-ranking</th>
                <th className="n">QPS at 0.90</th>
                <th className="n">QPS at 0.95</th>
                <th className="n">Best recall</th>
              </tr>
            </thead>
            <tbody>
              {families.map((f) => (
                <tr key={f.family}>
                  <td>{pqName(f)}</td>
                  <td className="n">{f.search_bytes_per_vector.toFixed(0)}</td>
                  <td className="n">{f.rerank ? f.rerank_bytes_per_vector.toFixed(0) : "none"}</td>
                  <td className="n">{at(f, "0.90")}</td>
                  <td className="n">{at(f, "0.95")}</td>
                  <td className="n">{f.best_recall.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  );
}

/** The finding in words, with its figures taken from the same data as the curves. */
function CompressionSummary({ families }: { families: PqFamily[] }) {
  const best = (dataset: string, method: PqFamily["method"], level: string) =>
    families
      .filter((f) => f.dataset === dataset && f.method === method && (method === "hnsw" || f.rerank) && f.qps_at[level] !== null)
      .reduce((a, b) => (b.qps_at[level]! > a.qps_at[level]! ? b : a));
  const full = best("arxiv-1m", "hnsw", "0.95");
  const codes = best("arxiv-1m", "hnsw-pq", "0.95");
  const faiss = best("arxiv-1m", "ivf-pq-refine", "0.95");
  const bytes = (f: PqFamily) => Math.round(f.search_bytes_per_vector).toLocaleString("en-US");
  return (
    <div className="prose mb-10">
      <p>
        On a million arXiv abstracts at recall 0.95, a search reads {bytes(codes)} bytes per vector instead of {bytes(full)}, and
        answers {qps(codes.qps_at["0.95"]!)} queries per second instead of {qps(full.qps_at["0.95"]!)}. Compression saves memory
        here, not time. FAISS IVF-PQ reads less, {bytes(faiss)} bytes, and answers {qps(faiss.qps_at["0.95"]!)}.
      </p>
      <p>
        FAISS comes out ahead on GloVe at every recall both reach. On SIFT it also keeps a precomputed table that its byte counts
        here leave out.
      </p>
    </div>
  );
}

function pqName(f: PqFamily): string {
  if (f.method === "hnsw") return "Lodestone, full vectors";
  const who = f.method === "hnsw-pq" ? "Lodestone graph" : "FAISS IVF-PQ";
  return `${who}, ${f.m}-byte codes${f.rerank ? ", re-ranked" : ""}`;
}

const sections: (Section & { title: string; intro: React.ReactNode; body: React.ReactNode })[] = [];

if (demo) {
  sections.push({
    id: "try",
    label: "Try it",
    title: "Search it here",
    intro: (
      <>
        {demo.papers.toLocaleString("en-US")} arXiv papers, each a {demo.dim}-number vector of its title and abstract, with
        their real categories and dates to filter by.
      </>
    ),
    body: <Demo megabytes={demoMegabytes()} first={demo} regions={demo.regions} />,
  });
}

const [random1, random01, far1] = filtered.headline;
sections.push({
  id: "filters",
  label: "Filters",
  title: "Search with a filter",
  intro: (
    <>
      A filter makes a graph index&apos;s job harder: the walk keeps landing on vectors that don&apos;t qualify, and when the
      ones that do lie far from the query it can stop before finding them. Lodestone counts the vectors that pass, samples
      how many pass near the query, and picks a scan or one of two walks.
    </>
  ),
  body: (
    <>
      <div className="mb-12 overflow-x-auto">
        <table className="tbl min-w-[560px]">
          <caption className="mb-3 text-left text-sm text-muted">
            The three settings chosen in advance as the headline: SIFT, one million vectors, recall@10 of 0.95
          </caption>
          <thead>
            <tr>
              <th>Filter</th>
              <th className="n">Passing</th>
              <th className="n">Lodestone QPS</th>
              <th className="n">hnswlib QPS</th>
              <th className="n">Best recall, each</th>
            </tr>
          </thead>
          <tbody>
            {[random1, random01, far1].map((h) => (
              <tr key={`${h.workload}-${h.level}`}>
                <td>{workloadName(h.workload)}</td>
                <td className="n">{share(h.level)}</td>
                <td className="n text-accent">{h.planner === null ? "never" : qps(h.planner)}</td>
                <td className="n">{h.hnswlib === null ? "never" : qps(h.hnswlib)}</td>
                <td className="n">
                  {h.plannerBest?.toFixed(3)} / {h.hnswlibBest?.toFixed(3)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="prose mb-12">
        <p>
          At 0.1% the planner scans the thousand or so vectors that pass, which is quicker than any walk. The third row is the
          hard case: the matches lie far from the query, and hnswlib&apos;s walk never reaches the target at any setting.
        </p>
        <p>
          Two criteria were fixed before any test query was searched. <b className="font-medium">Coverage passed:</b>{" "}
          Lodestone reaches recall 0.95 at all {filtered.plannerReaches} settings; hnswlib misses it at{" "}
          {filtered.settings - filtered.hnswlibReaches}, all with labels far from the query.{" "}
          <b className="font-medium">Speed failed:</b> Lodestone had to be at least as fast wherever hnswlib gets there, and it
          is slower at {filtered.slower} of those {filtered.hnswlibReaches}. Most of them are filters that let 10–50% of the
          vectors through, where the simpler walk is the better choice and the planner doesn&apos;t always make it.
        </p>
      </div>
      <FilterField cells={filtered.cells.filter((c) => c.dataset !== "yfcc-1m")} />
      <Picker
        label="Dataset"
        panels={["sift-128-euclidean", "glove-100-angular", "arxiv-1m"]
          .map((d) => ({ d, cells: [...filtered.cells, ...(arxiv?.cells ?? [])].filter((c) => c.dataset === d) }))
          .filter(({ cells }) => cells.length > 0)
          .map(({ d, cells }) => ({ name: datasetName(d), content: <FilterPanel dataset={d} cells={cells} /> }))}
      />
      <Source path="results/filtered/README.md">Method, ablations and every setting ↗</Source>
    </>
  ),
});

const lowest = repro.reduce((a, b) => (b.minRatio < a.minRatio ? b : a));
sections.push({
  id: "hnswlib",
  label: "hnswlib",
  title: "The index without a filter",
  intro: (
    <>
      Before adding anything, the plain HNSW index had to match the reference implementation: at least 80% of hnswlib&apos;s
      speed at every recall level both reach. The lowest ratio measured is {lowest.minRatio.toFixed(3)}, on{" "}
      {datasetName(lowest.dataset)} with M = {lowest.m} at recall {lowest.minAt.toFixed(2)}.
    </>
  ),
  body: (
    <>
      <Picker
        label="Dataset"
        panels={["sift-128-euclidean", "glove-100-angular"].map((d) => ({ name: datasetName(d), content: <ReproPanel dataset={d} /> }))}
      />
      <Source path="results/hnsw_repro/README.md">Protocol and all runs ↗</Source>
    </>
  ),
});

if (pq) {
  sections.push({
    id: "compression",
    label: "Compression",
    title: "Smaller vectors",
    intro: (
      <>
        Product quantization replaces each vector with a short code, so the part of the index a search touches shrinks. The
        order it gives is approximate; re-ranking the best candidates with the full vectors repairs most of that, if there is
        somewhere to keep them.
      </>
    ),
    body: (
      <>
        <CompressionSummary families={pq.families} />
        <Picker
          label="Dataset"
          panels={["sift-128-euclidean", "glove-100-angular", "arxiv-1m"]
            .map((d) => ({ d, families: pq.families.filter((f) => f.dataset === d) }))
            .filter(({ families }) => families.length > 0)
            .map(({ d, families }) => ({ name: datasetName(d), content: <CompressionPanel dataset={d} families={families} /> }))}
        />
        <Source path="results/pq/README.md">Method and every setting ↗</Source>
      </>
    ),
  });
}

const covid = beir.base.find((b) => b.dataset === "trec-covid")!;
sections.push({
  id: "quality",
  label: "Quality",
  title: "What approximation costs the reader",
  intro: (
    <>
      Recall measures the index against exact search. What someone searching sees is whether the relevant documents still
      come first, which nDCG@10 measures. These are three public retrieval benchmarks embedded with bge-base, each
      approximation compared with exact search over the same vectors.
    </>
  ),
  body: (
    <>
      <div className="overflow-x-auto">
        <table className="tbl min-w-[720px]">
          <caption className="mb-3 text-left text-sm text-muted">
            Change in nDCG@10 from searching compressed vectors, with 95% intervals over queries
          </caption>
          <thead>
            <tr>
              <th>Benchmark</th>
              <th className="n">Exact</th>
              <th className="n">Bytes per document</th>
              <th className="n">Compressed only</th>
              <th className="n">Best 256 re-ranked exactly</th>
            </tr>
          </thead>
          <tbody>
            {beir.base.flatMap((b) =>
              [...new Set(b.pq.map((r) => r.m))].map((m) => {
                const codes = b.pq.find((r) => r.m === m && r.rerank === 0)!;
                const rerank = b.pq.find((r) => r.m === m && r.rerank > 0)!;
                return (
                  <tr key={`${b.dataset}-${m}`}>
                    <td>{datasetName(b.dataset)}</td>
                    <td className="n">{b.exact.toFixed(4)}</td>
                    <td className="n">
                      {Math.round(codes.bytes)} <span className="text-muted">of {Math.round(b.fullBytes).toLocaleString("en-US")}</span>
                    </td>
                    <td className="n">
                      <Interval g={codes.ndcg} />
                    </td>
                    <td className="n">
                      <Interval g={rerank.ndcg} />
                    </td>
                  </tr>
                );
              }),
            )}
          </tbody>
        </table>
      </div>
      <p className="prose mt-6">
        Compressed vectors alone cost real quality. Re-ranking the best 256 candidates with their full vectors recovers nearly
        all of it, but those vectors then have to be kept somewhere.
      </p>
      <div className="mt-12 overflow-x-auto">
        <table className="tbl min-w-[720px]">
          <caption className="mb-3 text-left text-sm text-muted">
            Change in nDCG@10 from filtered search on {datasetName(covid.dataset)}, with a random share of the documents allowed
          </caption>
          <thead>
            <tr>
              <th className="n">Allowed</th>
              <th className="n">Exact</th>
              <th className="n">Lodestone&apos;s planner</th>
              <th className="n">hnswlib&apos;s walk</th>
            </tr>
          </thead>
          <tbody>
            {covid.filtered.map((r) => (
              <tr key={r.s}>
                <td className="n">{share(r.s)}</td>
                <td className="n">{r.exact.toFixed(4)}</td>
                <td className="n">
                  <Interval g={r.planner} />
                </td>
                <td className="n">
                  <Interval g={r.navigate} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="prose mt-6">
        Random filters are the easy case for both, and neither loses anything that can be told from zero. The benchmarks carry
        no metadata to build harder filters from.
      </p>
      <Source path="results/e2e/README.md">Method and all three benchmarks ↗</Source>
    </>
  ),
});

const by = Object.fromEntries(finetune.datasets.map((d) => [d.dataset, d]));
sections.push({
  id: "fine-tune",
  label: "Fine-tune",
  title: "A fine-tuned model that didn't pass",
  intro: (
    <>
      bge-base was fine-tuned on the training splits of SciFact and NFCorpus. The bar, set beforehand, was a gain in nDCG@10
      on both test sets with a 95% interval above zero. It cleared one.
    </>
  ),
  body: (
    <>
      <div className="overflow-x-auto">
        <table className="tbl min-w-[720px]">
          <thead>
            <tr>
              <th>Test set</th>
              <th className="n">bge-base</th>
              <th className="n">Fine-tuned</th>
              <th className="n">Change in nDCG@10</th>
              <th className="n">Change in recall@100</th>
              <th>Outcome</th>
            </tr>
          </thead>
          <tbody>
            {finetune.datasets.map((d) => (
              <tr key={d.dataset}>
                <td>{datasetName(d.dataset)}</td>
                <td className="n">{d.base.toFixed(4)}</td>
                <td className="n">{d.ft.toFixed(4)}</td>
                <td className="n">
                  <Interval g={d.ndcg} />
                </td>
                <td className="n">
                  <Interval g={d.recall} />
                </td>
                <td>{d.outcome}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="prose mt-6">
        <p>
          On NFCorpus it finds more of the relevant documents in its first hundred, but not measurably more in its first ten.
          On {datasetName("trec-covid")}, which it never trained on, it is worse by {Math.abs(by["trec-covid"].ndcg.delta).toFixed(3)}.
        </p>
        <p>
          Part of that drop comes from how the benchmark scores. {share(finetune.judged.base)} of bge-base&apos;s top ten had
          been judged for relevance, but only {share(finetune.judged.ft)} of the fine-tuned model&apos;s, and an unjudged
          document counts as irrelevant. On judged documents alone the change is <Interval g={finetune.judged.condensed} />.
        </p>
      </div>
      <Source path="results/finetune/README.md">Training protocol and all 18 checkpoints ↗</Source>
    </>
  ),
});

sections.push({
  id: "trials",
  label: "Trials",
  title: "Everything that was tried",
  intro: (
    <>
      Every configuration measured is a line in an append-only log, written before its result is used and chained by hash to
      the line before it. That includes the runs that failed and the ones a busy laptop spoiled.
    </>
  ),
  body: (
    <>
      <details className="data">
        <summary>
          {registry.trials.toLocaleString("en-US")} trials in {registry.studies.length} studies
        </summary>
        <div className="mt-3 overflow-x-auto">
          <table className="tbl min-w-[480px]">
            <thead>
              <tr>
                <th>Study</th>
                <th className="n">Trials</th>
                <th className="n">First</th>
                <th className="n">Last</th>
              </tr>
            </thead>
            <tbody>
              {registry.studies.map((s) => (
                <tr key={s.study}>
                  <td className="font-data text-[13px]">{s.study}</td>
                  <td className="n">{s.trials.toLocaleString("en-US")}</td>
                  <td className="n">{s.first}</td>
                  <td className="n">{s.last}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
      <p className="mt-2 break-all font-data text-xs text-muted">Latest entry {registry.head}</p>
    </>
  ),
});

sections.push({
  id: "limits",
  label: "Limits",
  title: "Limits",
  intro: "What these results don't show.",
  body: (
    <ul className="prose flex list-disc flex-col gap-3 pl-5">
      <li>Everything was measured on one laptop, single-threaded. None of it is claimed for other hardware.</li>
      <li>Filtered speeds leave out the time to work out which vectors pass, for every method alike. The README reports it separately.</li>
      <li>The planner&apos;s thresholds were fitted for each dataset except arXiv, where fitted ones might do better.</li>
      <li>Compressed search can&apos;t be combined with a filter yet.</li>
      <li>
        It runs on one machine and holds its index in memory. A collection takes one writer at a time, and tidying up after
        removals holds that writer up for about 10 seconds on 200,000 records.
      </li>
    </ul>
  ),
});

export default function Page() {
  return (
    <>
      <SiteHeader sections={sections} />
      <main className="flex-1">
        <div className="mx-auto max-w-[1440px] px-[var(--pad)] pb-14 pt-[clamp(56px,9vw,128px)]">
          <h1 className="display max-w-[14ch] text-[clamp(44px,8vw,120px)]">
            Lodestone<b>.</b>
          </h1>
          <p className="mt-8 max-w-[50ch] text-[clamp(18px,1.6vw,22px)] leading-relaxed">
            A vector search engine in C++20, built for queries that carry a filter. It finds 95% of the true nearest matches
            at all {filtered.settings} filter settings tested. hnswlib&apos;s filtered search falls short at{" "}
            {filtered.settings - filtered.hnswlibReaches}.
          </p>
          <div className="mt-12 grid max-w-[1100px] grid-cols-2 gap-8 sm:grid-cols-4">
            <Stat value={`${qps(random1.planner!)}/s`} label="1% passing, recall 0.95" />
            <Stat value={`${qps(random1.hnswlib!)}/s`} label="hnswlib, the same" />
            <Stat value={lowest.minRatio.toFixed(3)} label="Of hnswlib's speed, unfiltered, at worst" />
            <Stat value={registry.trials.toLocaleString("en-US")} label="Trials logged" />
          </div>
        </div>
        <div className="mx-auto flex max-w-[1100px] flex-col gap-28 border-t border-border px-[var(--pad)] pb-28 pt-16">
          {sections.map((s, i) => (
            <Block key={s.id} id={s.id} n={i + 1} title={s.title} intro={s.intro}>
              {s.body}
            </Block>
          ))}
        </div>
      </main>
      <Footer />
    </>
  );
}
