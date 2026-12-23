/**
 * lib/pins/shapes.ts
 *
 * The report's 3D figures as grids of pins: pure functions from the site's numbers to pin heights, the pins in the
 * accent, labels, and what the cursor reads at each pin. lib/pins/engine.ts draws them. Kept free of three.js and
 * the DOM, so they are cheap to test (shapes.test.ts). The interfaces are the Praxis report's.
 */

import { type Cell } from "@/lib/data";
import { datasetName, qps, share, workloadName } from "@/lib/format";

export interface PinView {
  /** turn around the vertical axis, radians; 0 looks straight down the rows */
  azimuth: number;
  /** angle above the floor, radians */
  elevation: number;
  /** how far a drag may turn the view either side, radians */
  turn?: number;
  fov?: number;
  /** >1 stands further back */
  fit?: number;
  /** the tallest pin the view should allow for, world units */
  height?: number;
  /** where the camera looks, as a share of `height` */
  lookY?: number;
  panX?: number;
  panZ?: number;
}

export interface PinLabel {
  text: string;
  /** column and row the label sits on (fractions allowed) */
  i: number;
  j: number;
  /** height in world units; default: just above that pin */
  y?: number;
  accent?: boolean;
  minor?: boolean;
}

export interface PinShape {
  cols: number;
  rows: number;
  /** per pin, row by row: height in world units (a pin is one unit apart from the next) */
  height: Float32Array;
  /** per pin, sRGB 0..1; -1 leaves the pin in the field's own greys */
  color?: Float32Array;
  /** per pin, 0..1: how much of the accent it takes */
  mask?: Float32Array;
  /** pins coloured all the way down (blocks of colour) rather than rising from dark metal to a coloured top */
  solid?: boolean;
  /** a level plane */
  plane?: { y: number; cols?: number; rows?: number } | null;
  labels?: PinLabel[];
  read?: (i: number, j: number) => string | null;
  view: PinView;
  /** radius of the cursor's light, in pins */
  light?: number;
  /** move to the new heights at once (a live chart), rather than sweeping across */
  quick?: boolean;
}

/** The tone of the less good side, as in the Fulcrum and Praxis reports: a muted blue-grey, sRGB. */
export const LOSS = [0.49, 0.58, 0.66];

/* ---------- the demo's papers ---------- */

export const MAP_COLS = 125;
export const MAP_ROWS = 80;
/** The most similar paper's height, in pins. */
export const PAPER_PEAK = 15;
const PAPER_FLOOR = 0.1;

/** What a paper is to the search: ruled out by the filter, let through, or one of the results. */
export const OUT = 0;
export const PASSES = 1;
export const RESULT = 2;

export interface PaperMap {
  /** the paper in each cell, row by row */
  paper: Uint16Array;
  /** the first preset search, by cell: similarity as a share of 255, and OUT, PASSES or RESULT */
  similarity: Uint8Array;
  state: Uint8Array;
}

/** Reads public/demo/map.bin (python/lodestone/demo_map.py). */
export function decodeMap(file: ArrayBuffer): PaperMap {
  const n = MAP_COLS * MAP_ROWS;
  if (file.byteLength !== 4 * n) throw new Error(`map.bin holds ${file.byteLength} bytes, not ${4 * n}`);
  const view = new DataView(file);
  return {
    paper: Uint16Array.from({ length: n }, (_, c) => view.getUint16(2 * c, true)),
    similarity: new Uint8Array(file, 2 * n, n),
    state: new Uint8Array(file, 3 * n, n),
  };
}

export interface Region {
  name: string;
  /** the middle of the category's papers, in cells */
  i: number;
  j: number;
}

export interface PaperField {
  /** by paper: cosine similarity to the query */
  similarity: ArrayLike<number>;
  /** by paper: OUT, PASSES or RESULT */
  state: ArrayLike<number>;
  /** the paper searched from, if it is one of these: left out of the scale, as it is its own perfect match */
  self?: number | null;
  /** what the cursor reads at a paper */
  read: (paper: number) => string;
}

/**
 * One pin per paper, similar papers near each other. Height is similarity to the query, from the median paper
 * (flat) to the closest; papers the filter rules out lie flat, and the results are in the accent. On a narrow
 * screen a pin stands for a square of four papers and shows the most relevant of them.
 */
export function paperShape(map: Pick<PaperMap, "paper">, field: PaperField, regions: Region[], narrow = false): PinShape & { paperAt: (i: number, j: number) => number } {
  const step = narrow ? 2 : 1;
  const cols = Math.ceil(MAP_COLS / step);
  const rows = Math.ceil(MAP_ROWS / step);
  const sorted = Float32Array.from(field.similarity).sort();
  const low = sorted[sorted.length >> 1];
  const self = field.self ?? null;
  const range = Math.max(1e-6, sorted[sorted.length - (self === null ? 1 : 2)] - low);

  const height = new Float32Array(cols * rows).fill(PAPER_FLOOR);
  const mask = new Float32Array(cols * rows);
  const color = new Float32Array(cols * rows * 3).fill(-1);
  const shown = new Int32Array(cols * rows).fill(-1);
  for (let c = 0; c < map.paper.length; c++) {
    const p = map.paper[c];
    const id = Math.floor(Math.floor(c / MAP_COLS) / step) * cols + Math.floor((c % MAP_COLS) / step);
    const old = shown[id];
    if (old >= 0 && (field.state[old] > field.state[p] || (field.state[old] === field.state[p] && field.similarity[old] >= field.similarity[p])))
      continue;
    shown[id] = p;
    const t = Math.min(1, Math.max(0, (field.similarity[p] - low) / range));
    height[id] = field.state[p] === OUT ? PAPER_FLOOR : PAPER_FLOOR + 0.35 + (PAPER_PEAK / step) * t ** 1.5;
    mask[id] = field.state[p] === RESULT ? 0.8 : 0;
    // a light stone, so the field reads against the page; darker where the filter has ruled a paper out
    color.set(field.state[p] === OUT ? [0.2, 0.21, 0.2] : [0.62, 0.62, 0.57], id * 3);
  }
  const paperAt = (i: number, j: number) => shown[j * cols + i];
  return {
    cols,
    rows,
    height,
    mask,
    color,
    solid: true,
    labels: regions.map((r) => ({ text: r.name, // on a phone, kept clear of the right edge
      i: Math.min(r.i, narrow ? 96 : MAP_COLS) / step, j: r.j / step, y: 2 / step, minor: true })),
    light: narrow ? 3 : 5,
    view: { azimuth: narrow ? -0.62 : -0.3, elevation: narrow ? 0.85 : 0.7, turn: 1.1, height: PAPER_PEAK / step, lookY: 0.1, fit: 0.96 },
    read: (i, j) => field.read(paperAt(i, j)),
    paperAt,
  };
}

/* ---------- every filter setting, against hnswlib ---------- */

export const RATIO_PEAK = 7;
const DATASETS = ["sift-128-euclidean", "glove-100-angular"];
const WORKLOADS = ["label-rand", "label-pos", "label-neg", "range-rand", "range-pos", "range-neg", "mixed"];
const SHORT: Record<string, string> = {
  "label-rand": "random",
  "label-pos": "near",
  "label-neg": "far",
  "range-rand": "random",
  "range-pos": "near",
  "range-neg": "far",
  mixed: "both",
};
const BLOCK = 2;

export type Outcome = "faster" | "slower" | "alone";

/** Which way a setting went: Lodestone faster, slower, or the only one to reach the recall. */
export function outcome(c: Cell): Outcome {
  if (c.hnswlib === null) return "alone";
  return (c.planner ?? 0) >= c.hnswlib ? "faster" : "slower";
}

/**
 * One block per setting: the kinds of filter across, SIFT then GloVe, and the share of vectors passing from 50% at
 * the front to 0.1% at the back. Height is the ratio of the two speeds on a log scale, whichever is the faster. A
 * setting where hnswlib never reaches the recall has no ratio: it is in the accent, at full height. Without the room
 * for a label under every column, only the groups are named (`compact`), or only the datasets (`narrow`).
 */
export function filterShape(all: Cell[], narrow = false, compact = narrow): PinShape {
  const cells = all.filter((c) => DATASETS.includes(c.dataset));
  const levels = [...new Set(cells.map((c) => c.level))].sort((a, b) => a - b); // the most selective at the back
  const kinds = DATASETS.flatMap((d, k) => [...(k ? [null] : []), ...WORKLOADS.map((w) => ({ d, w }))]);
  const pitch = BLOCK + 1;
  const cols = kinds.length * pitch - 1;
  const rows = levels.length * pitch - 1;
  const height = new Float32Array(cols * rows).fill(0.04);
  const mask = new Float32Array(cols * rows);
  const color = new Float32Array(cols * rows * 3).fill(-1);
  const find = (x: number, y: number) => {
    const kind = kinds[x];
    return kind ? cells.find((c) => c.dataset === kind.d && c.workload === kind.w && c.level === levels[y]) : undefined;
  };
  const octaves = (c: Cell) => Math.abs(Math.log2(c.planner! / c.hnswlib!));
  const top = Math.max(...cells.filter((c) => c.hnswlib !== null).map(octaves));
  kinds.forEach((_, x) =>
    levels.forEach((_, y) => {
      const c = find(x, y);
      if (!c) return;
      const how = outcome(c);
      const h = how === "alone" ? RATIO_PEAK : 0.25 + (RATIO_PEAK - 0.25) * (octaves(c) / top);
      for (let dj = 0; dj < BLOCK; dj++)
        for (let di = 0; di < BLOCK; di++) {
          const id = (y * pitch + dj) * cols + x * pitch + di;
          height[id] = h;
          if (how === "alone") mask[id] = 0.75;
          if (how === "slower") color.set(LOSS, id * 3);
        }
    }),
  );
  const mid = (k: number) => k * pitch + (BLOCK - 1) / 2;
  const starts = [0, WORKLOADS.length + 1];
  const labels: PinLabel[] = DATASETS.map((d, k) => ({
    text: datasetName(d),
    i: mid(starts[k] + (narrow ? 1 : 3)),
    j: rows + (narrow ? 2 : compact ? 4 : 5.4),
    y: 0.05,
  }));
  if (!narrow)
    for (const k of starts) {
      const j = rows + (compact ? 1.4 : 3.7);
      labels.push({ text: "LABELS", i: mid(k + 1), j, y: 0.05, minor: true }, { text: "RANGES", i: mid(k + 4), j, y: 0.05, minor: true });
      if (compact) labels.push({ text: "BOTH", i: mid(k + 6), j, y: 0.05, minor: true });
    }
  if (!compact)
    kinds.forEach((k, x) => k && labels.push({ text: SHORT[k.w], i: mid(x), j: rows + 0.8 + (x % 2) * 1.2, y: 0.05, minor: true }));
  levels.forEach((l, y) => (narrow ? y % 4 === 0 : y % 2 === 0) && labels.push({ text: share(l), i: -2.2, j: mid(y), y: 0.05, minor: true }));
  return {
    cols,
    rows,
    height,
    mask,
    color,
    labels,
    light: 2.4,
    view: { azimuth: -0.36, elevation: 0.62, turn: 0.9, height: RATIO_PEAK, lookY: narrow ? 0.2 : 0.02, fit: narrow ? 1.12 : 1.16 },
    read: (i, j) => {
      if (i % pitch === BLOCK || j % pitch === BLOCK) return null;
      const c = find(Math.floor(i / pitch), Math.floor(j / pitch));
      if (!c) return null;
      const where = `${datasetName(c.dataset)} · ${workloadName(c.workload)} · ${share(c.level)} passing`;
      if (c.hnswlib === null) return `${where} · ${qps(c.planner!)} QPS · hnswlib never reaches 0.95`;
      const r = c.planner! / c.hnswlib;
      return `${where} · ${qps(c.planner!)} against ${qps(c.hnswlib)} QPS · ${r < 10 ? r.toFixed(2) : r.toFixed(0)}×`;
    },
  };
}
