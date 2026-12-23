/**
 * components/Demo.tsx
 *
 * The engine itself, in the page: a small index of arXiv papers searched with a category and date filter. Nothing
 * is downloaded until the reader asks for it. Each search runs the planner and each plan it can choose, so the
 * table shows what the choice cost or saved; the exact scan's answer is what recall is measured against.
 *
 * Above it stands the collection as a field of pins. Until the engine is loaded it shows the first search, as the
 * native engine answered it; after that it follows the reader's, and a click on a pin searches from that paper.
 */

"use client";

import { useMemo, useState } from "react";
import { PapersField, PapersPlaceholder, previewField, usePaperMap } from "@/components/Fields";
import { type Answer, type Engine, loadEngine, type Plan } from "@/lib/engine";
import { isoDay } from "@/lib/format";
import { passing, type Source } from "@/lib/papers";
import { type PaperField, type PaperMap, type Region, RESULT } from "@/lib/pins/shapes";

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

function Results({ engine, map, regions }: { engine: Engine; map: PaperMap | null; regions: Region[] }) {
  const { meta } = engine;
  const [source, setSource] = useState<Source>({ preset: 0 });
  const [label, setLabel] = useState<number>(-2); // -2: the query paper's own category, -1: any
  const [since, setSince] = useState(0);

  const categories = useMemo(() => {
    const counts = new Array<number>(meta.names.length).fill(0);
    for (const l of meta.labels) counts[l] += 1;
    return counts.map((n, i) => ({ i, n })).filter((c) => c.n >= 20).sort((a, b) => b.n - a.n);
  }, [meta]);
  const last = useMemo(() => meta.days.reduce((a, b) => Math.max(a, b), 0), [meta]);

  // a paper picked on the map has a set of categories in no order, so "its own" is the first of them
  const picked = "paper" in source ? source.paper : null;
  const own = "preset" in source ? meta.queries[source.preset].label : meta.labels[meta.offsets[source.paper]];
  const chosen = label === -2 ? own : label;
  const from = since ? Math.floor(Date.UTC(since, 0, 1) / 86_400_000) : null;
  const to = from === null ? null : last;
  const runs = useMemo(() => {
    // a paper of the collection is its own nearest neighbour: ask for one more, and leave it out
    const k = picked === null ? K : K + 1;
    const others = (a: Answer): Answer => ({ ...a, ids: a.ids.filter((i) => i !== picked).slice(0, K) });
    return Object.fromEntries(
      (["auto", "exact", "traverse", "navigate"] as Plan[]).map((plan) => {
        const run = timed(() => engine.search(source, { k, ef: EF, plan, label: chosen, from, to }));
        return [plan, { ...run, answer: others(run.answer) }];
      }),
    ) as Record<Plan, Run>;
  }, [engine, source, picked, chosen, from, to]);
  const similarity = useMemo(() => engine.similar(source), [engine, source]);

  const { answer } = runs.auto;
  const truth = new Set(runs.exact.answer.ids);
  const recall = (a: Answer) => (truth.size ? a.ids.filter((i) => truth.has(i)).length / truth.size : 1);
  const categoriesOf = (i: number) => meta.labels.slice(meta.offsets[i], meta.offsets[i + 1]).map((l) => meta.names[l]).join(", ");

  const field = useMemo<PaperField>(() => {
    const state = passing(meta, { label: chosen, from, to });
    for (const i of answer.ids) state[i] = RESULT;
    return { similarity, state, self: picked, read: (i) => `${similarity[i].toFixed(2)} · ${meta.titles[i]}` };
  }, [meta, similarity, picked, chosen, from, to, answer]);

  return (
    <div data-testid="demo-results">
      {map && <PapersField map={map} field={field} regions={regions} onPick={(paper) => setSource({ paper })} />}
      <div className="mt-10 grid gap-5 md:grid-cols-[2fr_1fr_1fr]">
        <label className="field-l">
          Find papers like
          <select
            value={"preset" in source ? source.preset : -1}
            onChange={(e) => setSource({ preset: Number(e.target.value) })}
          >
            {picked !== null && (
              <option value={-1} disabled>
                {meta.titles[picked]}
              </option>
            )}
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
            <option value={-2}>
              {picked === null ? "The same as its own" : "One of its own"}
              {own >= 0 ? ` (${meta.names[own]})` : ""}
            </option>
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

export default function Demo({
  megabytes,
  first,
  regions,
}: {
  megabytes: string;
  /** the search the map shows before the engine is loaded */
  first: { query: string; category: string };
  regions: Region[];
}) {
  const map = usePaperMap();
  const preview = useMemo(() => map && previewField(map), [map]);
  const [state, setState] = useState<{ at: "idle" | "loading" } | { at: "ready"; engine: Engine } | { at: "failed"; why: string }>({
    at: "idle",
  });
  if (state.at === "ready") return <Results engine={state.engine} map={map} regions={regions} />;
  return (
    <>
      {map && preview ? <PapersField map={map} field={preview} regions={regions} /> : <PapersPlaceholder />}
      <p className="mt-6 max-w-[66ch] text-muted">
        Shown: the ten papers in {first.category} closest to &ldquo;{first.query}&rdquo;. Load the engine to change the search.
      </p>
      <div className="card mt-6 flex flex-wrap items-center justify-between gap-6 px-6 py-8">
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
    </>
  );
}
