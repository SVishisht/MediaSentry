import { useEffect, useRef } from "react"
import { BrowserWindow } from "@/components/cult/mock-browser-window"
import reportHtml from "@/data/demo_report.html?raw"

// The report is shown inside a shadow root rather than an iframe: its own styles stay isolated,
// and it renders in hosts that block embedded frames. Its `body` rule is mapped onto a wrapper.
function ReportPage() {
  const host = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const el = host.current
    if (!el) return
    const root = el.shadowRoot ?? el.attachShadow({ mode: "open" })
    const style = reportHtml.match(/<style>([\s\S]*?)<\/style>/)?.[1] ?? ""
    const body = reportHtml.match(/<body[^>]*>([\s\S]*?)<\/body>/)?.[1] ?? ""
    root.innerHTML = `<style>${style.replace(/(^|[}\s])body\{/g, "$1.page{")} :host{display:block;background:#fff}</style><div class="page">${body}</div>`
  }, [])
  return <div ref={host} className="h-full overflow-y-auto bg-white" role="document" aria-label="MediaSentry HTML report for the demo clip" />
}

export function Report() {
  return (
    <section id="report" className="border-b border-rule bg-bezel-deep/60" aria-labelledby="report-title">
      <div className="mx-auto max-w-[1180px] px-5 py-20 sm:px-8">
        <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)] lg:items-end">
          <h2 id="report-title" className="type-heading text-[clamp(2rem,4.4vw,3.2rem)]">
            What you get back.
          </h2>
          <p className="prose-measure text-[1.08rem] leading-[1.6] text-ink-soft">
            One JSON file that other tools can read, checked against a published schema, and one web page for people.
            This is the real page MediaSentry wrote for the clip at the top. It has no scripts and needs no internet.
          </p>
        </div>
        <div className="mt-10">
          <BrowserWindow url="file:///reports/demo_report.html" size="xl" headerStyle="full" variant="chrome" className="!h-[38rem] !max-w-none !mask-none bg-card">
            <ReportPage />
          </BrowserWindow>
        </div>
      </div>
    </section>
  )
}
