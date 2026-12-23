/**
 * components/Fields.tsx
 *
 * The report's 3D figures, drawn as fields of pins (components/PinChart.tsx) like the Fulcrum and Praxis reports':
 * the demo's papers, and every filter setting against hnswlib. Each has a flat version for the first paint and for
 * devices without WebGL, and its numbers are also in text or a table on the page. Hover (or tap) reads a pin;
 * drag turns the field; double click turns it back.
 */

"use client";

import { type ReactNode, useEffect, useMemo, useRef, useState } from "react";
import PinChart from "./PinChart";
import type { Cell } from "@/lib/data";
import { BASE } from "@/lib/engine";
import { decodeMap, filterShape, outcome, OUT, type PaperField, type PaperMap, paperShape, type PinShape, type Region, RESULT } from "@/lib/pins/shapes";
import { useCompact, useNarrow } from "@/lib/pins/support";

function Legend({ children }: { children: ReactNode }) {
  return <p className="cap mb-3 text-[11px] leading-relaxed">{children}</p>;
}

/** A field of pins seen from above: a square per pin, lighter where it is taller. */
function Flat({ shape, height }: { shape: PinShape | null; height: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const g = ref.current?.getContext("2d");
    if (!g || !shape) return;
    const peak = shape.view.height ?? 1;
    g.clearRect(0, 0, shape.cols * 4, shape.rows * 4);
    shape.height.forEach((h, id) => {
      const own = shape.color && shape.color[id * 3] >= 0 ? [...shape.color.slice(id * 3, id * 3 + 3)] : [0.92, 0.9, 0.86];
      const t = 0.15 + 0.85 * Math.min(1, h / peak);
      g.fillStyle = shape.mask?.[id] ? "#ff5a24" : `rgba(${own.map((v) => Math.round(v * 255)).join(", ")}, ${t})`;
      g.fillRect((id % shape.cols) * 4, Math.floor(id / shape.cols) * 4, 3, 3);
    });
  }, [shape]);
  return (
    <div className="flex items-center justify-center" style={{ height }} aria-hidden="true">
      {shape && (
        <canvas
          ref={ref}
          width={shape.cols * 4}
          height={shape.rows * 4}
          className="h-full w-full object-contain"
          style={{ imageRendering: "pixelated" }}
        />
      )}
    </div>
  );
}

/* ---------- the demo's papers ---------- */

/** The layout, and the first search as the native engine answered it. Null until loaded, or if it can't be. */
export function usePaperMap(): PaperMap | null {
  const [map, setMap] = useState<PaperMap | null>(null);
  useEffect(() => {
    let gone = false;
    fetch(`${BASE}/demo/map.bin`)
      .then((r) => (r.ok ? r.arrayBuffer() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then((b) => !gone && setMap(decodeMap(b)))
      .catch(() => {}); // the demo works without its map
    return () => {
      gone = true;
    };
  }, []);
  return map;
}

/** The first search before the engine is loaded, by paper: what map.bin holds by cell. */
export function previewField(map: PaperMap): PaperField {
  const n = map.paper.length;
  const similarity = new Float32Array(n);
  const state = new Uint8Array(n);
  map.paper.forEach((p, c) => {
    similarity[p] = map.similarity[c] / 255;
    state[p] = map.state[c];
  });
  const what = (s: number) => (s === RESULT ? "one of the ten results" : s === OUT ? "ruled out by the filter" : "passes the filter");
  return { similarity, state, read: (p) => `Similarity ${similarity[p].toFixed(2)} · ${what(state[p])}` };
}

export function PapersField({
  map,
  field,
  regions,
  onPick,
}: {
  map: PaperMap;
  field: PaperField;
  regions: Region[];
  onPick?: (paper: number) => void;
}) {
  const narrow = useNarrow();
  const shape = useMemo(
    () => paperShape(map, field, narrow ? regions.slice(0, 3) : regions, narrow),
    [map, field, regions, narrow],
  );
  const height = narrow ? "300px" : "560px";
  return (
    <figure data-testid="papers-field">
      <Legend>
        {narrow ? "Each pin is four papers, showing the closest" : "Each pin is a paper"} · similar papers stand together · height is similarity to the query · flat: ruled
        out by the filter · orange: the results
      </Legend>
      <PinChart
        shape={shape}
        name="The search, over every paper"
        height={height}
        fallback={<Flat shape={shape} height={height} />}
        onPick={onPick && ((i, j) => onPick(shape.paperAt(i, j)))}
        pickHint={onPick && "press a pin to search from it"}
      />
    </figure>
  );
}

/** Holds the field's place until its data is in, so the page doesn't jump. */
export function PapersPlaceholder() {
  return <div className="h-[430px] min-[760px]:h-[635px]" aria-hidden="true" />;
}

/* ---------- every filter setting ---------- */

export function FilterField({ cells }: { cells: Cell[] }) {
  const narrow = useNarrow();
  const compact = useCompact();
  const shape = useMemo(() => filterShape(cells, narrow, compact), [cells, narrow, compact]);
  const height = narrow ? "330px" : "500px";
  const count = (o: ReturnType<typeof outcome>) => cells.filter((c) => outcome(c) === o).length;
  return (
    <figure className="mb-14" data-testid="filter-field">
      <Legend>
        Each block is a filter setting · height is the ratio of the two speeds at recall 0.95, on a log scale · grey: Lodestone is
        faster, {count("faster")} · blue-grey: hnswlib is, {count("slower")} · orange, at full height: hnswlib never gets there,{" "}
        {count("alone")} · 50% passing at the front, 0.1% at the back
      </Legend>
      <PinChart
        shape={shape}
        name="Lodestone against hnswlib"
        height={height}
        fallback={<Flat shape={shape} height={height} />}
      />
    </figure>
  );
}
