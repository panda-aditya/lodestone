import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { report } from "@/lib/data";
import { passing, similarities } from "@/lib/papers";
import { decodeMap, filterShape, MAP_COLS, outcome, OUT, paperShape, PASSES, RESULT } from "./shapes";

const file = (name: string) => readFileSync(new URL(`../../public/demo/${name}`, import.meta.url));
const bytes = (name: string) => {
  const b = file(name);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
};
const map = decodeMap(bytes("map.bin"));
const meta = JSON.parse(file("meta.json").toString());
const expected = JSON.parse(file("expected.json").toString());

describe("the paper map", () => {
  it("has every paper once", () => {
    expect(new Set(map.paper).size).toBe(meta.papers);
  });
  it("shows the native engine's first search", () => {
    const label = meta.queries[0].label;
    const native = expected.cases.find((c: { q: number; label: number; range: unknown; plan: string }) => c.q === 0 && c.label === label && !c.range && c.plan === "auto");
    const results = [...map.paper].filter((_, c) => map.state[c] === RESULT);
    expect(results.sort((a, b) => a - b)).toEqual([...native.ids].sort((a: number, b: number) => a - b));
    const allowed = passing(meta, { label, from: null, to: null });
    map.paper.forEach((p, c) => expect(map.state[c] !== OUT).toBe(allowed[p] === 1));
  });
  it("agrees with the similarities the page computes", () => {
    const live = similarities(new Int8Array(bytes("vectors.bin")), new Int8Array(bytes("queries.bin")).slice(0, meta.dim));
    map.paper.forEach((p, c) => expect(Math.abs(live[p] - map.similarity[c] / 255)).toBeLessThan(0.003));
  });
});

describe("paperShape", () => {
  const n = map.paper.length;
  const similarity = Float32Array.from({ length: n }, (_, p) => p / n);
  const state = new Uint8Array(n).fill(PASSES);
  state[n - 1] = RESULT;
  state[n - 2] = OUT;
  const field = { similarity, state, read: (p: number) => String(p) };
  const cell = (p: number) => map.paper.indexOf(p);
  it("raises what is similar and flattens what the filter rules out", () => {
    const s = paperShape(map, field, []);
    expect(s.height[cell(n - 1)]).toBe(Math.max(...s.height));
    expect(s.height[cell(n - 2)]).toBe(Math.min(...s.height));
    expect(s.mask![cell(n - 1)]).toBeGreaterThan(0);
    expect(s.read!(cell(5) % MAP_COLS, Math.floor(cell(5) / MAP_COLS))).toBe("5");
  });
  it("leaves the paper searched from out of the scale", () => {
    const s = paperShape(map, { ...field, self: n - 1, similarity: similarity.map((v, p) => (p === n - 1 ? 9 : v)) }, []);
    expect(s.height[cell(n - 1)]).toBeCloseTo(s.height[cell(n - 3)], 1);
  });
  it("keeps the results when a pin stands for four papers", () => {
    const s = paperShape(map, field, [], true);
    expect([...s.mask!].filter((m) => m > 0)).toHaveLength(1);
    expect(s.cols * s.rows).toBeLessThan(n / 3);
  });
});

describe("filterShape", () => {
  const cells = report.filtered.cells.filter((c) => c.dataset !== "yfcc-1m");
  const shape = filterShape(cells);
  it("counts the settings as the text does", () => {
    const { settings, slower, hnswlibReaches } = report.filtered;
    expect(cells).toHaveLength(settings);
    expect(cells.filter((c) => outcome(c) === "slower")).toHaveLength(slower);
    expect(cells.filter((c) => outcome(c) === "alone")).toHaveLength(settings - hnswlibReaches);
    expect([...shape.mask!].filter((m) => m > 0)).toHaveLength(4 * (settings - hnswlibReaches));
    expect([...shape.color!].filter((v) => v >= 0)).toHaveLength(3 * 4 * slower);
  });
  it("reads a block and not a gap", () => {
    expect(shape.read!(0, shape.rows - 1)).toMatch(/^SIFT-128 · Random labels · 50% passing · .+×$/);
    expect(shape.read!(2, 0)).toBeNull();
  });
});
