// Runs the WebAssembly build on the demo's files and compares it with the native engine's answers
// (python/lodestone/demo.py writes them to expected.json): the rebuilt index must have the native index
// file's checksum, and every preset query, under every filter and plan, must return the same papers at the
// same distances, bit for bit.
//   npm run check-wasm [-- DEMO_DIR]
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const site = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const dir = path.resolve(process.argv[2] ?? path.join(site, "public", "demo"));
const wasm = path.join(site, "public", "wasm");
const create = (await import(pathToFileURL(path.join(wasm, "lodestone.mjs")).href)).default;
const engine = await create({ wasmBinary: readFileSync(path.join(wasm, "lodestone.wasm")) });

const bytes = (f) => new Uint8Array(readFileSync(path.join(dir, f)));
const int8 = (f) => {
  const b = bytes(f);
  return new Int8Array(b.buffer, b.byteOffset, b.byteLength);
};
const meta = JSON.parse(readFileSync(path.join(dir, "meta.json"), "utf8"));
const expected = JSON.parse(readFileSync(path.join(dir, "expected.json"), "utf8"));

const demo = new engine.Demo();
const loaded = demo.load(
  bytes("graph.bin"), int8("vectors.bin"),
  Uint32Array.from(meta.offsets), Uint32Array.from(meta.labels), Int32Array.from(meta.days),
);
if (!loaded.ok) throw new Error(loaded.message);
if (loaded.checksum !== expected.checksum) throw new Error(`index checksum ${loaded.checksum}, native ${expected.checksum}`);

const queries = int8("queries.bin");
let wrong = 0;
for (const c of expected.cases) {
  const r = demo.search(queries.slice(c.q * meta.dim, (c.q + 1) * meta.dim), {
    k: expected.k, ef: expected.ef, plan: c.plan, label: c.label,
    from: c.range ? c.range[0] : null, to: c.range ? c.range[1] : null, ...meta.planner,
  });
  if (!r.ok) throw new Error(r.message);
  const same = r.ids.length === c.ids.length && r.ids.every((id, i) => id === c.ids[i] && r.distances[i] === c.distances[i]);
  if (!same && wrong++ < 5) console.error(`query ${c.q}, label ${c.label}, range ${c.range}, ${c.plan}:\n  wasm   ${r.ids}\n  native ${c.ids}`);
}
demo.delete();
if (wrong) {
  console.error(`${wrong} of ${expected.cases.length} searches differ from the native engine`);
  process.exit(1);
}
console.log(`wasm: index ${loaded.checksum} rebuilt, ${expected.cases.length} searches identical to the native engine`);
