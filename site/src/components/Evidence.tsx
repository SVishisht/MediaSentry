import { useState } from "react"
import factsJson from "@/data/facts.json"

interface VideoResult {
  file: string
  frames: number
  accuracy: number
  clean_usable: number
  clean_total: number
  defects_found: number
  defects_total: number
  planted_freezes_found: number
  false_freezes_clean: number
  clean_clips: number
}
interface Facts {
  model_version: string
  real_video: { sets: { name: string; what: string; role: string; off: VideoResult; on: VideoResult }[] }
  real_photos: { source: string; images: number; macro_f1: number }
  synthetic: { test_images: number; test_macro_f1: number; baseline_test_macro_f1: number; images: number; scenes: number }
  temporal: {
    clips: number
    overall: Record<string, { precision: number; recall: number; truth_intervals: number }>
    false_freezes_on_moving_clips: number
  }
  speed: { cpu: string; cores: number; fps_2t: number; realtime_2t: number }
  speed_mac: { cpu: string; fps_2t: number; realtime_2t: number }
}
const facts = factsJson as unknown as Facts

// Series colours, validated together on the card surface (dataviz validator: all checks pass).
const SERIES = [
  { key: "off" as const, name: "Trained model alone", color: "var(--color-blurry)" },
  { key: "on" as const, name: "With the neighbour check", color: "var(--color-usable)" },
]

const pct = (x: number) => `${(x * 100).toFixed(x === 1 ? 0 : 1)}%`

function Chart() {
  const [hover, setHover] = useState<string | null>(null)
  const sets = facts.real_video.sets
  return (
    <figure className="rounded-[22px] border border-rule bg-card p-6 sm:p-8">
      <figcaption>
        <p className="text-lg font-semibold">Frames labelled correctly on real video</p>
        <p className="mt-1 text-sm text-ink-soft">
          Each group: a clean clip plus the same clip with planted problems. Frames within half a second of a
          problem&apos;s edge are not scored.
        </p>
      </figcaption>
      <ul className="mt-5 flex flex-wrap gap-x-6 gap-y-2 text-sm" aria-label="Legend">
        {SERIES.map((s) => (
          <li key={s.key} className="flex items-center gap-2">
            <span className="h-3 w-3 rounded-[3px]" style={{ background: s.color }} aria-hidden="true" />
            {s.name}
          </li>
        ))}
      </ul>
      <div className="mt-6 space-y-7" role="img" aria-label="Bar chart; the same numbers are in the table below.">
        {sets.map((set) => (
          <div key={set.name}>
            <div className="flex flex-wrap items-baseline justify-between gap-x-4">
              <span className="font-semibold">{set.name}</span>
              <span className="text-xs text-ink-soft">
                {set.what}, {set.on.frames.toLocaleString()} frames · {set.role}
              </span>
            </div>
            <div className="mt-2 space-y-[2px]">
              {SERIES.map((s) => {
                const r = set[s.key]
                const id = `${set.name}-${s.key}`
                return (
                  <div
                    key={s.key}
                    className="group relative grid grid-cols-[1fr_3.5rem] items-center gap-3 py-[3px]"
                    onPointerEnter={() => setHover(id)}
                    onPointerLeave={() => setHover(null)}
                  >
                    <div className="h-4 rounded-r-[4px] bg-bezel-deep">
                      <div className="h-full rounded-r-[4px]" style={{ width: `${Math.max(0.6, r.accuracy * 100)}%`, background: s.color }} />
                    </div>
                    <span className="text-right font-mono text-sm tabular-nums">{pct(r.accuracy)}</span>
                    {hover === id && (
                      <div className="pointer-events-none absolute -top-12 left-0 z-10 rounded-lg bg-ink px-3 py-2 text-xs text-bezel shadow-lg">
                        {s.name}: {Math.round(r.accuracy * r.frames)} of {r.frames} frames right · clean frames called usable{" "}
                        {r.clean_usable}/{r.clean_total} · planted problems found {r.defects_found}/{r.defects_total}
                      </div>
                    )}
                  </div>
                )
              })}
            </div>
          </div>
        ))}
      </div>
      <details className="mt-7 text-sm">
        <summary className="cursor-pointer font-semibold">Show as a table</summary>
        <div className="mt-3 overflow-x-auto">
          <table className="w-full text-left">
            <thead className="text-ink-soft">
              <tr>
                <th className="py-1 pr-4 font-normal">Clips</th>
                <th className="py-1 pr-4 font-normal">Frames</th>
                <th className="py-1 pr-4 font-normal">Model alone</th>
                <th className="py-1 pr-4 font-normal">With the check</th>
                <th className="py-1 pr-4 font-normal">Problems found</th>
                <th className="py-1 font-normal">Result file</th>
              </tr>
            </thead>
            <tbody className="font-mono tabular-nums">
              {sets.map((s) => (
                <tr key={s.name} className="border-t border-rule">
                  <td className="py-1.5 pr-4 font-sans">{s.name}</td>
                  <td className="py-1.5 pr-4">{s.on.frames}</td>
                  <td className="py-1.5 pr-4">{pct(s.off.accuracy)}</td>
                  <td className="py-1.5 pr-4">{pct(s.on.accuracy)}</td>
                  <td className="py-1.5 pr-4">
                    {s.on.defects_found}/{s.on.defects_total}
                  </td>
                  <td className="py-1.5 text-xs">{s.on.file}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </figure>
  )
}

export function Evidence() {
  const final = facts.real_video.sets[facts.real_video.sets.length - 1]
  const falseFreezes = facts.real_video.sets.reduce((a, s) => a + s.on.false_freezes_clean, 0)
  const cleanClips = facts.real_video.sets.reduce((a, s) => a + s.on.clean_clips, 0)
  const frozen = facts.temporal.overall.frozen
  return (
    <section id="evidence" className="border-b border-rule" aria-labelledby="evidence-title">
      <div className="mx-auto max-w-[1180px] px-5 py-20 sm:px-8">
        <h2 id="evidence-title" className="type-heading max-w-[18ch] text-[clamp(2rem,4.4vw,3.2rem)]">
          It failed on real video first.
        </h2>
        <div className="mt-8 grid gap-12 lg:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
          <div className="prose-measure space-y-5 text-[1.08rem] leading-[1.65] text-ink-soft">
            <p>
              MediaSentry learned from pictures it drew itself, and those pictures are crisper than anything a real
              camera records. Shown real CCTV footage, it called almost every frame blurry.
            </p>
            <p>
              Moving its line did not help: a plain wall and a busy street differ in sharpness by more than a blur
              changes either of them. So MediaSentry now asks a better question about video. Not &ldquo;is this frame
              sharp?&rdquo; but &ldquo;is this frame much softer than the ones around it?&rdquo;
            </p>
            <p>
              Every attempt was written down with its pass mark before the test videos were opened. One model change
              failed that bar twice and was not shipped. The neighbour check passed, on three real videos it had never
              seen: <strong className="text-ink">{Math.round(final.on.accuracy * final.on.frames)} of {final.on.frames}</strong>{" "}
              frames right and all {final.on.defects_total} planted problems found.
            </p>
            <p className="text-base">
              What is still open: it reported {falseFreezes} freezes in {cleanClips} clean real clips, where nothing was
              wrong but nothing moved either. Problems made by a real camera, rather than added afterwards, have not been
              tested yet.
            </p>
          </div>
          <Chart />
        </div>

        <dl className="mt-16 grid gap-px overflow-hidden rounded-[22px] border border-rule bg-rule sm:grid-cols-2 lg:grid-cols-4">
          {[
            [`${facts.speed_mac.realtime_2t.toFixed(1)}x`, `faster than playback for 720p video on an ${facts.speed_mac.cpu} laptop (${Math.round(facts.speed_mac.fps_2t)} frames a second; ${facts.speed.realtime_2t.toFixed(1)}x on a ${facts.speed.cores}-core cloud machine)`],
            [
              `${Math.round(frozen.recall * 100)}%`,
              `of ${frozen.truth_intervals} freezes planted in generated test clips were found, with ${facts.temporal.false_freezes_on_moving_clips} false alarms in clips that keep moving`,
            ],
            ["240", "deliberately broken files fed in: no crash, no hang, a clear error each time"],
            ["0 bytes", "of difference between reports made with 1 thread and with 8: same answer on any number of cores"],
          ].map(([big, small]) => (
            <div key={small} className="bg-card p-6">
              <dt className="type-heading text-4xl tabular-nums">{big}</dt>
              <dd className="mt-2 text-sm leading-snug text-ink-soft">{small}</dd>
            </div>
          ))}
        </dl>
      </div>
    </section>
  )
}
