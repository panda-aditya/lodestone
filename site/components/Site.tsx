/**
 * components/Site.tsx
 *
 * The pieces shared with adityapanda.dev: the mark, the header whose mark and name lead home, with "/ Lodestone"
 * saying where you are, the section pills and the code; numbered section headings; the footer.
 */

export const SITE_URL = "https://adityapanda.dev";
export const REPO_URL = "https://github.com/panda-aditya/lodestone";
export const BLOB = `${REPO_URL}/blob/main`;

export type Section = { id: string; label: string };

export function Mark() {
  return (
    <span className="mark" aria-hidden="true">
      {Array.from({ length: 9 }, (_, k) => (
        <i key={k} />
      ))}
    </span>
  );
}

export function SiteHeader({ sections }: { sections: Section[] }) {
  return (
    <header className="sticky top-0 z-30 border-b border-border bg-canvas/85 backdrop-blur-md">
      <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-x-3 gap-y-2 sm:gap-x-6 px-[var(--pad)] py-3">
        <div className="flex items-center gap-3">
          <a href={SITE_URL} className="flex min-h-11 items-center gap-3 no-underline" aria-label="Aditya Panda, home">
            <Mark />
            <b className="text-base font-semibold tracking-[-0.01em]">Aditya Panda</b>
          </a>
          <span className="font-data text-xs uppercase tracking-[0.08em] text-muted">/ Lodestone</span>
        </div>
        <nav aria-label="Sections" className="order-3 flex w-full gap-1.5 overflow-x-auto lg:order-none lg:w-auto">
          {sections.map((s) => (
            <a key={s.id} href={`#${s.id}`} className="pill shrink-0">
              {s.label}
            </a>
          ))}
        </nav>
        <a
          href={REPO_URL}
          className="pill min-h-11 px-3 text-ink sm:px-4"
          target="_blank"
          rel="noopener noreferrer"
          aria-label="Lodestone on GitHub (opens in a new tab)"
        >
          GitHub ↗
        </a>
      </div>
    </header>
  );
}

/** A numbered section with its heading and opening paragraph. */
export function Block({
  id,
  n,
  title,
  intro,
  children,
}: {
  id: string;
  n: number;
  title: string;
  intro: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <section id={id} aria-labelledby={`${id}-h`}>
      <h2 className="doc-h" id={`${id}-h`}>
        <i>{String(n).padStart(2, "0")}</i>
        {title}
      </h2>
      <p className="prose-mute mt-4 max-w-[66ch]">{intro}</p>
      <div className="mt-9">{children}</div>
    </section>
  );
}

export function Stat({ value, label }: { value: string; label: string }) {
  return (
    <div className="stat">
      <b className="font-data">{value}</b>
      <span>{label}</span>
    </div>
  );
}

export function Source({ path, children }: { path: string; children: React.ReactNode }) {
  return (
    <a className="hl" href={`${BLOB}/${path}`} target="_blank" rel="noopener noreferrer">
      {children}
    </a>
  );
}

export function Footer() {
  return (
    <footer className="border-t border-border">
      <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-4 px-[var(--pad)] py-8 text-sm text-muted">
        <p>Code under the MIT licence. Paper titles and metadata from arXiv, CC0.</p>
        <nav aria-label="More" className="flex flex-wrap gap-4">
          <a className="hl" href={REPO_URL} target="_blank" rel="noopener noreferrer">
            Code
          </a>
          <a className="hl" href="https://fulcrum.adityapanda.dev/">
            Fulcrum
          </a>
          <a className="hl" href="https://praxis.adityapanda.dev/">
            Praxis
          </a>
          <a className="hl" href={SITE_URL}>
            adityapanda.dev
          </a>
        </nav>
      </div>
    </footer>
  );
}
