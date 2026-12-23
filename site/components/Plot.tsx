/**
 * components/Plot.tsx
 *
 * A line chart of a few series over one x axis, drawn at build time and read with the pointer or the arrow keys:
 * a crosshair snaps to the nearest x and the readout gives every series there. Lodestone is the accent line; what
 * it is compared with is grey and dashed, and both are named at the line's end. A point a method never reached is
 * null and leaves a gap. The page gives the same numbers in a table.
 */

"use client";

import { useState } from "react";
import { decades, scale } from "@/lib/scale";
import { qps, share, short } from "@/lib/format";

export type Series = { name: string; reference?: boolean; points: [number, number | null][] };

const FORMATS = {
  qps,
  share,
  recall: (v: number) => v.toFixed(2),
};
type Format = keyof typeof FORMATS;

const W = 560;
const H = 320;
const BOX = { left: 52, right: 14, top: 14, bottom: 40 };

export default function Plot({
  label,
  series,
  xLabel,
  yLabel,
  xFormat,
  yFormat,
  xTicks,
  xLog = false,
  reversed = false,
  missing = "never",
}: {
  label: string;
  series: Series[];
  xLabel: string;
  yLabel: string;
  xFormat: Format;
  yFormat: Format;
  xTicks: number[];
  xLog?: boolean;
  /** largest x on the left */
  reversed?: boolean;
  /** the readout for a null */
  missing?: string;
}) {
  const [at, setAt] = useState<number | null>(null);
  const xs = [...new Set(series.flatMap((s) => s.points.map((p) => p[0])))].sort((a, b) => (reversed ? b - a : a - b));
  const ys = decades(series.flatMap((s) => s.points.flatMap((p) => (p[1] === null ? [] : [p[1]]))));
  const x = scale(xs[0], xs.at(-1)!, BOX.left, W - BOX.right, xLog, xTicks);
  const y = scale(ys[0], ys.at(-1)!, H - BOX.bottom, BOX.top, true, ys);
  const fx = FORMATS[xFormat];
  const fy = FORMATS[yFormat];

  const nearest = (clientX: number, box: DOMRect) => {
    const px = ((clientX - box.left) / box.width) * W;
    let best = 0;
    xs.forEach((v, i) => {
      if (Math.abs(x.at(v) - px) < Math.abs(x.at(xs[best]) - px)) best = i;
    });
    return best;
  };
  const path = (s: Series) => {
    let pen = false;
    return [...s.points]
      .sort((a, b) => a[0] - b[0])
      .map(([a, b]) => {
        if (b === null) {
          pen = false;
          return "";
        }
        const c = `${pen ? "L" : "M"}${x.at(a).toFixed(1)},${y.at(b).toFixed(1)}`;
        pen = true;
        return c;
      })
      .join("");
  };
  const here = at === null ? null : xs[at];
  const value = (s: Series, v: number) => s.points.find((p) => p[0] === v)?.[1] ?? null;

  return (
    <div className="plot">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`${label}. Left and right arrow keys read the values.`}
        tabIndex={0}
        onPointerMove={(e) => setAt(nearest(e.clientX, e.currentTarget.getBoundingClientRect()))}
        onPointerLeave={() => setAt(null)}
        onBlur={() => setAt(null)}
        onKeyDown={(e) => {
          const step = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
          if (!step) return;
          e.preventDefault();
          setAt((i) => Math.max(0, Math.min(xs.length - 1, (i ?? (step > 0 ? -1 : xs.length)) + step)));
        }}
      >
        {ys.map((v) => (
          <g key={v}>
            <line className="grid" x1={BOX.left} x2={W - BOX.right} y1={y.at(v)} y2={y.at(v)} />
            <text x={BOX.left - 8} y={y.at(v) + 4} textAnchor="end">
              {short(v)}
            </text>
          </g>
        ))}
        {xTicks.map((v) => (
          <text key={v} x={x.at(v)} y={H - BOX.bottom + 18} textAnchor="middle">
            {fx(v)}
          </text>
        ))}
        <text x={BOX.left} y={H - 4}>
          {xLabel}
        </text>
        {here !== null && <line className="cross" x1={x.at(here)} x2={x.at(here)} y1={BOX.top} y2={H - BOX.bottom} />}
        {[...series].reverse().map((s) => (
          <g key={s.name} className={s.reference ? "ref" : undefined}>
            <path className="s" d={path(s)} />
            {s.points.map(([a, b]) =>
              b === null ? null : <circle key={a} className="d" cx={x.at(a)} cy={y.at(b)} r={a === here ? 5.5 : 4} />,
            )}
          </g>
        ))}
      </svg>
      {here !== null && (
        <div
          className="tip"
          style={{
            top: 8,
            ...(x.at(here) > W / 2 ? { right: `${100 - ((x.at(here) - 10) / W) * 100}%` } : { left: `${((x.at(here) + 10) / W) * 100}%` }),
          }}
        >
          <span className="text-muted">
            {xLabel} {fx(here)}
          </span>
          {series.map((s) => {
            const v = value(s, here);
            return (
              <div key={s.name}>
                <i className={s.reference ? "key ref" : "key"} />
                <b>{v === null ? missing : fy(v)}</b> {s.name}
              </div>
            );
          })}
        </div>
      )}
      <p className="sr-only" aria-live="polite">
        {here !== null &&
          `${xLabel} ${fx(here)}: ${series.map((s) => `${s.name} ${value(s, here) === null ? missing : fy(value(s, here)!)}`).join(", ")} ${yLabel}`}
      </p>
    </div>
  );
}

/** The two-line legend every chart on the page shares. */
export function Legend({ ours, theirs, note }: { ours: string; theirs: string; note?: string }) {
  return (
    <p className="mb-5 flex flex-wrap gap-x-6 gap-y-2 text-sm text-muted">
      <span>
        <i className="key" />
        {ours}
      </span>
      <span>
        <i className="key ref" />
        {theirs}
      </span>
      {note && <span>{note}</span>}
    </p>
  );
}
