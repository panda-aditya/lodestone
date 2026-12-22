/**
 * components/Picker.tsx
 *
 * A row of pills that chooses which of several prepared panels is shown. Every panel is in the page's HTML, so
 * the figures can be found and read without a script; the others are only hidden.
 */

"use client";

import { type ReactNode, useState } from "react";

export default function Picker({ label, panels }: { label: string; panels: { name: string; content: ReactNode }[] }) {
  const [on, setOn] = useState(0);
  return (
    <div>
      <div role="group" aria-label={label} className="mb-8 flex flex-wrap gap-2">
        {panels.map((p, i) => (
          <button key={p.name} type="button" className="pill" aria-pressed={i === on} onClick={() => setOn(i)}>
            {p.name}
          </button>
        ))}
      </div>
      {panels.map((p, i) => (
        <div key={p.name} hidden={i !== on}>
          {p.content}
        </div>
      ))}
    </div>
  );
}
