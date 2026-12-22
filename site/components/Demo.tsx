/**
 * components/Demo.tsx
 *
 * The engine itself, in the page: a small index of arXiv papers searched with a category and date filter. Nothing
 * is downloaded until the reader asks for it. Each search runs the planner and each plan it can choose, so the
 * table shows what the choice cost or saved; the exact scan's answer is what recall is measured against.
 */

"use client";

import { useMemo, useState } from "react";
import { type Answer, type Engine, loadEngine, type Plan } from "@/lib/engine";
import { isoDay } from "@/lib/format";

const K = 10;
const EF = 64;
const PASSES = 25;

const PLANS: [Plan, string][] = [
  ["exact", "Scan the papers that pass"],
  ["traverse", "Walk through neighbours of neighbours"],
  ["navigate", "Walk as hnswlib does"],
];
const PLAN_NAME: Record<Plan, string> = { auto: "Planner", ...Object.fromEntries(PLANS) } as Record<Plan, string>;

type Run = { answer: Answer; micros: number };

/** The same search repeated, for a time the browser's coarse clock can resolve. */
function timed(search: () => Answer): Run {
  const answer = search();
  const t0 = performance.now();
  for (let i = 0; i < PASSES; ++i) search();
  return { answer, micros: ((performance.now() - t0) * 1000) / PASSES };
}

function Results({ engine }: { engine: Engine }) {
  const { meta } = engine;
  const [query, setQuery] = useState(0);
  const [label, setLabel] = useState<number>(-2); // -2: the query paper's own category, -1: any
  const [since, setSince] = useState(0);

  const categories = useMemo(() => {
    const counts = new Array<number>(meta.names.length).fill(0);
    for (const l of meta.labels) counts[l] += 1;
    return counts.map((n, i) => ({ i, n })).filter((c) => c.n >= 20).sort((a, b) => b.n - a.n);
  }, [meta]);
  const last = useMemo(() => meta.days.reduce((a, b) => Math.max(a, b), 0), [meta]);

  const paper = meta.queries[query];
  const chosen = label === -2 ? paper.label : label;
  const runs = useMemo(() => {
    const from = since ? Math.floor(Date.UTC(since, 0, 1) / 86_400_000) : null;
    const request = (plan: Plan) => ({ k: K, ef: EF, plan, label: chosen, from, to: from === null ? null : last });
    return Object.fromEntries(
      (["auto", "exact", "traverse", "navigate"] as Plan[]).map((p) => [p, timed(() => engine.search(query, request(p)))]),
    ) as Record<Plan, Run>;
  }, [engine, query, chosen, since, last]);

  const { answer } = runs.auto;
  const truth = new Set(runs.exact.answer.ids);
  const recall = (a: Answer) => (truth.size ? a.ids.filter((i) => truth.has(i)).length / truth.size : 1);
  const categoriesOf = (i: number) => meta.labels.slice(meta.offsets[i], meta.offsets[i + 1]).map((l) => meta.names[l]).join(", ");

  return (
    <div data-testid="demo-results">
      <div className="grid gap-5 md:grid-cols-[2fr_1fr_1fr]">
        <label className="field-l">
          Find papers like
          <select value={query} onChange={(e) => setQuery(Number(e.target.value))}>
            {meta.queries.map((q, i) => (
              <option key={q.id} value={i}>
                {q.title}
              </option>
            ))}
          </select>
        </label>
        <label className="field-l">
          In category
          <select value={label} onChange={(e) => setLabel(Number(e.target.value))}>
            <option value={-2}>The same as its own{paper.label >= 0 ? ` (${meta.names[paper.label]})` : ""}</option>
            <option value={-1}>Any</option>
            {categories.map((c) => (
              <option key={c.i} value={c.i}>
                {meta.names[c.i]} · {c.n.toLocaleString("en-US")}
              </option>
            ))}
          </select>
        </label>
        <label className="field-l">
          First posted
          <select value={since} onChange={(e) => setSince(Number(e.target.value))}>
            <option value={0}>Any time</option>
            {[2010, 2015, 2018, 2020, 2022, 2024].map((y) => (
              <option key={y} value={y}>
                {y} or later
              </option>
            ))}
          </select>
        </label>
      </div>

      <p className="mt-8 max-w-[66ch]" aria-live="polite" data-testid="demo-summary">
        {answer.passing.toLocaleString("en-US")} of {meta.papers.toLocaleString("en-US")} papers pass the filter. The planner chose
        to <b className="font-medium text-accent">{PLAN_NAME[answer.plan].toLowerCase()}</b> and compared the query with{" "}
        {answer.compared.toLocaleString("en-US")} vectors.
      </p>

      <div className="mt-6 grid gap-10 lg:grid-cols-[3fr_2fr]">
        <ol className="flex flex-col">
          {answer.ids.map((id) => (
            <li key={id} className="grid gap-1 border-b border-border/60 py-3">
              <a href={`https://arxiv.org/abs/${meta.ids[id]}`} target="_blank" rel="noopener noreferrer" className="hover:text-accent">
                {meta.titles[id]}
              </a>
              <span className="font-data text-xs text-muted">
                {isoDay(meta.days[id]).slice(0, 4)} · {categoriesOf(id)}
              </span>
            </li>
          ))}
          {answer.ids.length === 0 && <li className="py-3 text-muted">No paper passes this filter.</li>}
        </ol>
        <div className="overflow-x-auto">
          <table className="tbl">
            <caption className="mb-3 text-left text-sm text-muted">The same search by each plan, in this browser</caption>
            <thead>
              <tr>
                <th>Plan</th>
                <th className="n">Recall</th>
                <th className="n">Compared</th>
                <th className="n">Time</th>
              </tr>
            </thead>
            <tbody>
              {PLANS.map(([p, name]) => (
                <tr key={p} className={p === answer.plan ? "hi" : undefined}>
                  <td>{name}</td>
                  <td className="n">{recall(runs[p].answer).toFixed(1)}</td>
                  <td className="n">{runs[p].answer.compared.toLocaleString("en-US")}</td>
                  <td className="n">{Math.round(runs[p].micros).toLocaleString("en-US")} µs</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="prose-mute mt-4 text-sm">
            At this size a scan is often the quickest plan. The measured results below are on a million vectors, where it
            stops being one. WebAssembly runs the engine&apos;s scalar kernel, so these times are slower than the native
            ones; the answers are the same, bit for bit.
          </p>
        </div>
      </div>
      <p className="mt-6 font-data text-xs text-muted">Index checksum {engine.checksum}, the same as the native build&apos;s</p>
    </div>
  );
}

export default function Demo({ megabytes }: { megabytes: string }) {
  const [state, setState] = useState<{ at: "idle" | "loading" } | { at: "ready"; engine: Engine } | { at: "failed"; why: string }>({
    at: "idle",
  });
  if (state.at === "ready") return <Results engine={state.engine} />;
  return (
    <div className="card flex flex-wrap items-center justify-between gap-6 px-6 py-8">
      <p className="max-w-[52ch] text-muted">
        {state.at === "failed"
          ? `The index didn't load: ${state.why}. Check the connection and try again.`
          : "The engine runs in this page. Loading it downloads the index and its vectors once; every search after that stays on your machine."}
      </p>
      <button
        type="button"
        className="btn"
        disabled={state.at === "loading"}
        onClick={() => {
          setState({ at: "loading" });
          loadEngine().then(
            (engine) => setState({ at: "ready", engine }),
            (e: unknown) => setState({ at: "failed", why: e instanceof Error ? e.message : String(e) }),
          );
        }}
      >
        {state.at === "loading" ? "Loading…" : `Load the index (${megabytes} MB)`}
      </button>
    </div>
  );
}
