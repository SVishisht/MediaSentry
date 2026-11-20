import { useEffect, useMemo, useRef, useState } from "react"
import { motion, useReducedMotion } from "motion/react"
import { LightBoard } from "@/components/cult/lightboard"
import { StripeBgGuides } from "@/components/cult/stripe-bg-guides"
import { VERDICT, VERDICT_HEX, timecode, type ClassName, type TimelineData } from "@/lib/verdict"
import timelineJson from "@/data/timeline.json"
import atlasUrl from "@/assets/demo_atlas.jpg"

const data = timelineJson as unknown as TimelineData
const TRUTH_TO_CLASS: Record<string, ClassName | "freeze"> = {
  blurred: "blurry",
  dark: "underexposed",
  overexposed: "overexposed",
  black: "black_frame",
  frozen: "freeze",
}

function frozenAt(t: number) {
  return data.freezes.find((f) => t >= f.start && t <= f.end)
}

export function Hero() {
  const n = data.frames.length
  const [index, setIndex] = useState(0)
  const [touched, setTouched] = useState(false)
  const reduce = useReducedMotion()
  const raf = useRef<number | null>(null)

  // One orchestrated moment: on load the playhead sweeps the clip once, then hands over.
  useEffect(() => {
    if (reduce || touched) return
    const start = performance.now()
    const duration = 9000
    const tick = (now: number) => {
      const p = Math.min(1, (now - start) / duration)
      setIndex(Math.round(p * (n - 1)))
      if (p < 1) raf.current = requestAnimationFrame(tick)
    }
    const delay = window.setTimeout(() => (raf.current = requestAnimationFrame(tick)), 900)
    return () => {
      window.clearTimeout(delay)
      if (raf.current) cancelAnimationFrame(raf.current)
    }
  }, [reduce, touched, n])

  const frame = data.frames[index]
  const freeze = frozenAt(frame.t)
  const verdictKey: ClassName | "freeze" = freeze && frame.label === "usable" ? "freeze" : frame.label
  const verdict = VERDICT[verdictKey]
  const { columns, tile_width, tile_height } = data.atlas
  const rows = Math.ceil(n / columns)
  const col = index % columns
  const row = Math.floor(index / columns)
  const ledText = `${verdict.short}   ${timecode(frame.t)}   `

  const cells = useMemo(
    () =>
      data.frames.map((f, i) => {
        const fr = frozenAt(f.t)
        const key: ClassName | "freeze" = fr && f.label === "usable" ? "freeze" : f.label
        return { i, key }
      }),
    []
  )

  const pct = (t: number) => `${(t / data.duration) * 100}%`

  return (
    <section className="relative overflow-hidden border-b border-rule" aria-labelledby="hero-title">
      <StripeBgGuides
        columnCount={12}
        className="opacity-50"
        glowColor="var(--color-freeze)"
        glowOpacity={0.35}
        animationDuration={14}
        maxActiveColumns={2}
        contained
      />
      <div className="relative mx-auto max-w-[1180px] px-5 pb-16 pt-10 sm:px-8 lg:pt-16">
        <h1 id="hero-title" className="type-display max-w-[13ch] text-[clamp(2.75rem,8.4vw,6.6rem)]">
          Find the broken seconds in any video.
        </h1>
        <div className="mt-7 grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,20rem)] lg:items-end">
          <p className="prose-measure text-[1.18rem] leading-[1.55] text-ink-soft">
            MediaSentry watches a video frame by frame and tells you exactly where it goes blurry, too dark,
            blown out, black or frozen. It runs on your own computer, in C++, and explains every verdict.
          </p>
          <p className="text-[0.95rem] leading-snug text-ink-soft lg:text-right">
            Below is a 20-second test clip with five problems hidden in it. Drag along the strip to see what
            MediaSentry found.
          </p>
        </div>

        {/* The monitor */}
        <div className="mt-10 overflow-hidden rounded-[22px] bg-panel text-on-panel shadow-[0_30px_80px_-40px_rgba(18,22,25,0.6)]">
          <div className="grid grid-cols-[minmax(0,1fr)] lg:grid-cols-[minmax(0,1fr)_19rem]">
            <div className="relative">
              <div
                role="img"
                aria-label={`Frame at ${timecode(frame.t)}: ${verdict.name}`}
                className="aspect-video w-full bg-black"
                style={{
                  backgroundImage: `url(${atlasUrl})`,
                  backgroundSize: `${columns * 100}% ${rows * 100}%`,
                  backgroundPosition: `${columns > 1 ? (col / (columns - 1)) * 100 : 0}% ${rows > 1 ? (row / (rows - 1)) * 100 : 0}%`,
                  imageRendering: "auto",
                }}
                data-tile={`${tile_width}x${tile_height}`}
              />
              <div className="pointer-events-none absolute left-4 top-4 rounded-md bg-black/60 px-2 py-1 font-mono text-sm tabular-nums text-on-panel">
                {timecode(frame.t)}
              </div>
              <motion.div
                key={verdictKey}
                initial={{ opacity: 0, y: -6 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.18 }}
                className="pointer-events-none absolute right-4 top-4 rounded-md px-3 py-1 text-sm font-semibold"
                style={{ background: verdict.color, color: verdict.ink }}
              >
                {verdict.name}
              </motion.div>
            </div>

            <aside className="flex min-w-0 flex-col gap-5 border-t border-panel-line p-5 lg:border-l lg:border-t-0">
              <div className="overflow-hidden rounded-lg bg-black px-2 py-2" aria-hidden="true">
                <LightBoard
                  text={ledText}
                  rows={7}
                  lightSize={5}
                  gap={1}
                  updateInterval={70}
                  // In this board, glyph pixels use textDim and the space around them textBright.
                  colors={{
                    background: "rgba(255,255,255,0.05)",
                    textDim: VERDICT_HEX[verdictKey],
                    drawLine: VERDICT_HEX[verdictKey] + "aa",
                    textBright: "rgba(255,255,255,0.07)",
                  }}
                />
              </div>
              <div>
                <p className="text-sm text-on-panel-soft">How sure the model is about this frame</p>
                <ul className="mt-3 space-y-2">
                  {data.classes.map((c, k) => (
                    <li key={c} className="grid grid-cols-[6.5rem_1fr_3rem] items-center gap-2 text-sm">
                      <span className={c === frame.label ? "text-on-panel" : "text-on-panel-soft"}>{VERDICT[c].name}</span>
                      <span className="h-2 overflow-hidden rounded-full bg-panel-line">
                        <span
                          className="block h-full rounded-full transition-[width] duration-150"
                          style={{ width: `${Math.max(1, frame.p[k] * 100)}%`, background: VERDICT[c].color === VERDICT.black_frame.color ? "#e8ece9" : VERDICT[c].color }}
                        />
                      </span>
                      <span className="text-right font-mono text-xs tabular-nums text-on-panel-soft">
                        {(frame.p[k] * 100).toFixed(frame.p[k] > 0.995 || frame.p[k] < 0.005 ? 0 : 1)}%
                      </span>
                    </li>
                  ))}
                </ul>
              </div>
              <p className="mt-auto text-sm leading-snug text-on-panel-soft">
                {freeze
                  ? `Nothing changes between these frames: a freeze from ${timecode(freeze.start)} to ${timecode(freeze.end)}.`
                  : frame.black
                    ? "Almost every pixel is black."
                    : "Frame " + (index + 1) + " of " + n + " sampled (5 per second)."}
              </p>
            </aside>
          </div>

          {/* Two lanes: what was hidden in the clip, and what MediaSentry reported */}
          <div className="border-t border-panel-line px-5 pb-5 pt-4">
            <div className="grid grid-cols-[6.5rem_1fr] items-center gap-x-3 gap-y-2 text-xs text-on-panel-soft">
              <span>Hidden in clip</span>
              <div className="relative h-3 rounded-sm bg-panel-raised">
                {data.truth.map((t, k) => {
                  const key = TRUTH_TO_CLASS[t.type]
                  if (!key) return null
                  return (
                    <span
                      key={k}
                      className="absolute top-0 h-full rounded-sm"
                      style={{ left: pct(t.start), width: pct(t.end - t.start), background: key === "black_frame" ? "#e8ece9" : VERDICT[key].color }}
                      title={`${VERDICT[key].name}: ${timecode(t.start)} to ${timecode(t.end)}`}
                    />
                  )
                })}
              </div>
              <span>MediaSentry found</span>
              <div className="relative">
                <div className="flex h-10 overflow-hidden rounded-sm" aria-hidden="true">
                  {cells.map((c) => (
                    <span
                      key={c.i}
                      className="h-full flex-1"
                      style={{
                        background: c.key === "usable" ? "#2c3236" : c.key === "black_frame" ? "#e8ece9" : VERDICT[c.key].color,
                        opacity: Math.abs(c.i - index) < 1 ? 1 : 0.92,
                      }}
                    />
                  ))}
                </div>
                <span
                  className="pointer-events-none absolute -top-1 bottom-[-4px] w-[3px] -translate-x-1/2 rounded-full bg-on-panel shadow-[0_0_0_2px_rgba(0,0,0,0.5)]"
                  style={{ left: `${((index + 0.5) / n) * 100}%` }}
                />
                <input
                  type="range"
                  className="scrub absolute inset-0 h-full"
                  min={0}
                  max={n - 1}
                  value={index}
                  aria-label="Scrub through the test clip"
                  aria-valuetext={`${timecode(frame.t)}, ${verdict.name}`}
                  onChange={(e) => {
                    setTouched(true)
                    setIndex(Number(e.target.value))
                  }}
                  onPointerDown={() => setTouched(true)}
                />
              </div>
              <span />
              <div className="flex justify-between font-mono tabular-nums">
                <span>00:00.0</span>
                <span>{timecode(data.duration)}</span>
              </div>
            </div>
          </div>
        </div>
        <p className="mt-3 text-xs text-ink-soft">
          Real output: every frame, label and score above comes from <code className="font-mono">{data.source}</code>,
          analyzed in {data.elapsed.toFixed(2)} s on {data.threads} threads.
        </p>
      </div>
    </section>
  )
}
