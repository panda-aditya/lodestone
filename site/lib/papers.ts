/**
 * lib/papers.ts
 *
 * What the demo's 3D field needs to know about each paper beyond the engine's answer: how similar it is to the
 * query, and whether the filter lets it through. The search itself is the engine's; this only colours the map.
 */

import type { Meta } from "@/lib/engine";

/** A query: one of the preset ones, or a paper of the collection. */
export type Source = { preset: number } | { paper: number };

export interface Wanted {
  /** a category's index, or -1 for any */
  label: number;
  /** days since 1970, both included, or null for any date */
  from: number | null;
  to: number | null;
}

/** The cosine similarity of a query to every row of an int8 matrix. */
export function similarities(vectors: Int8Array, query: Int8Array): Float32Array {
  const dim = query.length;
  const out = new Float32Array(vectors.length / dim);
  let qq = 0;
  for (let k = 0; k < dim; k++) qq += query[k] * query[k];
  for (let i = 0, at = 0; i < out.length; i++) {
    let dot = 0;
    let vv = 0;
    for (let k = 0; k < dim; k++, at++) {
      const v = vectors[at];
      dot += v * query[k];
      vv += v * v;
    }
    out[i] = dot / Math.sqrt(vv * qq);
  }
  return out;
}

/** For every paper, 1 if the filter lets it through and 0 if not: the same rule as the engine's FilterIndex. */
export function passing(meta: Pick<Meta, "papers" | "days" | "offsets" | "labels">, want: Wanted): Uint8Array {
  const out = new Uint8Array(meta.papers);
  for (let i = 0; i < meta.papers; i++) {
    const day = meta.days[i];
    if (want.from !== null && day < want.from) continue;
    if (want.to !== null && day > want.to) continue;
    let ok = want.label < 0;
    for (let k = meta.offsets[i]; !ok && k < meta.offsets[i + 1]; k++) ok = meta.labels[k] === want.label;
    out[i] = ok ? 1 : 0;
  }
  return out;
}
