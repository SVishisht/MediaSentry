const BARS = ["usable", "blurry", "underexposed", "overexposed", "black_frame", "freeze"]

export function Mark({ className = "" }: { className?: string }) {
  return (
    <span className={`inline-flex h-5 items-stretch gap-[2px] ${className}`} aria-hidden="true">
      {BARS.map((b) => (
        <span key={b} className="w-[5px] rounded-[1px]" style={{ background: `var(--color-${b})` }} />
      ))}
    </span>
  )
}

const LINKS = [
  ["#try", "Try it"],
  ["#how", "How it works"],
  ["#evidence", "Evidence"],
  ["#run", "Run it"],
]

export function Header() {
  return (
    <header className="sticky top-0 z-30 border-b border-rule/70 bg-bezel/85 backdrop-blur">
      <div className="mx-auto flex max-w-[1180px] items-center justify-between gap-4 px-5 py-3 sm:px-8">
        <a href="#top" className="flex items-center gap-3 text-[1.05rem] font-bold">
          <Mark />
          <span className="type-condensed tracking-tight" style={{ fontVariationSettings: '"wdth" 112' }}>
            MediaSentry
          </span>
        </a>
        <nav aria-label="Sections" className="hidden gap-6 text-sm text-ink-soft md:flex">
          {LINKS.map(([href, label]) => (
            <a key={href} href={href} className="hover:text-ink">
              {label}
            </a>
          ))}
        </nav>
        <a
          href="https://github.com/SVishisht/MediaSentry"
          className="rounded-full border border-ink/80 px-4 py-1.5 text-sm font-semibold hover:bg-ink hover:text-bezel"
        >
          GitHub
        </a>
      </div>
    </header>
  )
}

export function Footer() {
  return (
    <footer className="border-t border-rule bg-panel text-on-panel-soft">
      <div className="mx-auto grid max-w-[1180px] gap-8 px-5 py-12 text-sm sm:px-8 md:grid-cols-[1fr_auto]">
        <div className="space-y-3">
          <p className="flex items-center gap-3 text-on-panel">
            <Mark /> MediaSentry: a video quality inspector in C++17 with a small trained model.
          </p>
          <p className="prose-measure">
            Every number on this page is read from a result file in the repository when the page is built
            (<code className="font-mono text-xs">site/scripts/build_data.py</code>). Evaluation details, including what
            failed: <code className="font-mono text-xs">docs/EVALUATION.md</code>.
          </p>
        </div>
        <div className="space-y-2 md:text-right">
          <p>
            Interface pieces adapted from{" "}
            <a className="underline hover:text-on-panel" href="https://www.cult-ui.com/">
              Cult UI
            </a>{" "}
            (MIT).
          </p>
          <p>Typefaces: Archivo and JetBrains Mono (SIL Open Font License).</p>
          <p>Photo: &ldquo;china.jpg&rdquo; by danielbuechele, CC BY 2.0.</p>
        </div>
      </div>
    </footer>
  )
}
