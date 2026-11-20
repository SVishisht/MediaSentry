import { useState } from "react"
import { TextureCard, TextureCardContent } from "@/components/cult/texture-card"

const REPO = "https://github.com/SVishisht/MediaSentry"

const STEPS: { label: string; code: string }[] = [
  {
    label: "Get it and install what it needs (macOS: setup_macos.sh)",
    code: "git clone https://github.com/SVishisht/MediaSentry.git\ncd MediaSentry\nscripts/setup_linux.sh",
  },
  { label: "Build and run every test", code: "scripts/build.sh && scripts/test.sh" },
  {
    label: "Check a video of your own",
    code: "build/release/mediasentry analyze my_video.mp4 \\\n  --model models/model.json \\\n  --output report.json --html report.html",
  },
  { label: "Or watch it find planted problems in a clip it makes itself", code: "scripts/demo.sh --keep-model" },
]

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false)
  return (
    <button
      type="button"
      className="rounded-md border border-panel-line px-2 py-1 text-xs text-on-panel-soft hover:text-on-panel"
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text)
          setCopied(true)
          window.setTimeout(() => setCopied(false), 1600)
        } catch {
          setCopied(false)
        }
      }}
    >
      {copied ? "Copied" : "Copy"}
    </button>
  )
}

export function RunIt() {
  return (
    <section id="run" aria-labelledby="run-title">
      <div className="mx-auto grid max-w-[1180px] gap-12 px-5 py-20 sm:px-8 lg:grid-cols-[minmax(0,0.8fr)_minmax(0,1.2fr)]">
        <div>
          <h2 id="run-title" className="type-heading text-[clamp(2rem,4.4vw,3.2rem)]">
            Run it on your machine.
          </h2>
          <p className="prose-measure mt-5 text-[1.08rem] leading-[1.6] text-ink-soft">
            Linux or macOS, a C++17 compiler, FFmpeg and OpenCV. No account, no upload, no internet once it is installed.
            The training pictures, the test videos and the model all come out of the repository itself.
          </p>
          <a
            href={REPO}
            className="mt-8 inline-flex items-center rounded-full bg-ink px-5 py-3 text-sm font-semibold text-bezel hover:bg-panel-raised"
          >
            Open the code on GitHub
          </a>
        </div>
        <TextureCard>
          <TextureCardContent className="space-y-5 p-5 sm:p-6">
            {STEPS.map((s, i) => (
              <div key={s.label}>
                <p className="mb-2 text-sm font-semibold text-ink">
                  <span className="mr-2 tabular-nums text-ink-soft">{i + 1}</span>
                  {s.label}
                </p>
                <div className="flex items-start justify-between gap-3 rounded-xl bg-panel p-4">
                  <pre className="overflow-x-auto font-mono text-[0.82rem] leading-relaxed text-on-panel">
                    <code>{s.code}</code>
                  </pre>
                  <CopyButton text={s.code} />
                </div>
              </div>
            ))}
          </TextureCardContent>
        </TextureCard>
      </div>
    </section>
  )
}
