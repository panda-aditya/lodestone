/**
 * lib/engine.ts
 *
 * Lodestone's core compiled to WebAssembly (site/wasm), and the demo's files. The module is served from
 * public/wasm and loaded with an import the bundler leaves alone, so its own loader finds the .wasm beside it
 * under the site's base path. Calls return { ok }; a refused input is { ok: false, message }, not an exception.
 */

export const BASE = process.env.NEXT_PUBLIC_BASE_PATH ?? "";

export type Plan = "auto" | "exact" | "traverse" | "navigate";

export interface Request {
  k: number;
  ef: number;
  plan: Plan;
  /** a category's index, or -1 for any */
  label: number;
  /** days since 1970, both included, or null for any date */
  from: number | null;
  to: number | null;
  exactThreshold: number;
  probeLimit: number;
  navigateRate: number;
}

export interface Answer {
  ok: true;
  ids: number[];
  distances: number[];
  plan: Plan;
  passing: number;
  compared: number;
  micros: number;
}

type Failure = { ok: false; message: string };

interface Demo {
  load(graph: Uint8Array, vectors: Int8Array, offsets: Uint32Array, labels: Uint32Array, days: Int32Array):
    | { ok: true; size: number; dim: number; checksum: string }
    | Failure;
  search(query: Int8Array, request: Request): Answer | Failure;
}

export interface Meta {
  papers: number;
  dim: number;
  ids: string[];
  titles: string[];
  days: number[];
  names: string[];
  offsets: number[];
  labels: number[];
  queries: { id: string; title: string; label: number }[];
  planner: Pick<Request, "exactThreshold" | "probeLimit" | "navigateRate">;
}

export interface Engine {
  meta: Meta;
  checksum: string;
  search(query: number, request: Omit<Request, keyof Meta["planner"]>): Answer;
}

async function fetched(name: string): Promise<Response> {
  const r = await fetch(`${BASE}/demo/${name}`);
  if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
  return r;
}

export async function loadEngine(): Promise<Engine> {
  const url = `${BASE}/wasm/lodestone.mjs`;
  const [module, meta, vectors, graph, queries] = await Promise.all([
    import(/* webpackIgnore: true */ /* turbopackIgnore: true */ url).then((m) => m.default() as Promise<{ Demo: new () => Demo }>),
    fetched("meta.json").then((r) => r.json() as Promise<Meta>),
    fetched("vectors.bin").then((r) => r.arrayBuffer()),
    fetched("graph.bin").then((r) => r.arrayBuffer()),
    fetched("queries.bin").then((r) => r.arrayBuffer()),
  ]);
  const demo = new module.Demo();
  const loaded = demo.load(
    new Uint8Array(graph), new Int8Array(vectors),
    Uint32Array.from(meta.offsets), Uint32Array.from(meta.labels), Int32Array.from(meta.days),
  );
  if (!loaded.ok) throw new Error(loaded.message);
  const all = new Int8Array(queries);
  return {
    meta,
    checksum: loaded.checksum,
    search(q, request) {
      const r = demo.search(all.slice(q * meta.dim, (q + 1) * meta.dim), { ...request, ...meta.planner });
      if (!r.ok) throw new Error(r.message);
      return r;
    },
  };
}
