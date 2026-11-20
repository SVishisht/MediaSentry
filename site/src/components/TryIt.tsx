import { useLayoutEffect, useRef, useState } from "react"
import { motion } from "motion/react"
import { VERDICT, type SliderData } from "@/lib/verdict"
import sliderJson from "@/data/slider.json"
import photoUrl from "@/assets/photo.jpg"

const data = sliderJson as unknown as SliderData
const ONE = data.gains.indexOf(1)

export function TryIt() {
  const [si, setSi] = useState(0)
  const [gi, setGi] = useState(ONE)
  const box = useRef<HTMLDivElement>(null)
  const [scale, setScale] = useState(1)

  // The photo is measured at 640 px wide; scale the preview blur to the width it is shown at.
  useLayoutEffect(() => {
    const el = box.current
    if (!el) return
    const ro = new ResizeObserver(() => setScale(el.clientWidth / data.width))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  const cell = data.grid[si][gi]
  const v = VERDICT[cell.label]
  const sigma = data.sigmas[si]
  const gain = data.gains[gi]

  return (
    <section id="try" className="border-b border-rule" aria-labelledby="try-title">
      <div className="mx-auto grid max-w-[1180px] gap-10 px-5 py-20 sm:px-8 lg:grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)]">
        <div>
          <h2 id="try-title" className="type-heading text-[clamp(2rem,4.4vw,3.2rem)]">
            Try to fool it.
          </h2>
          <p className="prose-measure mt-5 text-[1.08rem] leading-[1.6] text-ink-soft">
            Defocus this photo or change its light. At some point MediaSentry stops calling it usable. Nobody
            wrote that point down as a rule: it was learned from 5,400 pictures MediaSentry rendered for itself.
          </p>

          <div className="mt-8 space-y-7">
            <label className="block">
              <span className="flex items-baseline justify-between text-sm font-semibold">
                Focus
                <span className="font-mono text-xs font-normal tabular-nums text-ink-soft">
                  {sigma === 0 ? "sharp" : `blurred by ${sigma} px`}
                </span>
              </span>
              <input
                className="knob mt-2"
                type="range"
                min={0}
                max={data.sigmas.length - 1}
                value={si}
                onChange={(e) => setSi(Number(e.target.value))}
                aria-valuetext={sigma === 0 ? "sharp" : `blurred by ${sigma} pixels`}
              />
            </label>
            <label className="block">
              <span className="flex items-baseline justify-between text-sm font-semibold">
                Light
                <span className="font-mono text-xs font-normal tabular-nums text-ink-soft">{gain.toFixed(2)}x</span>
              </span>
              <input
                className="knob mt-2"
                type="range"
                min={0}
                max={data.gains.length - 1}
                value={gi}
                onChange={(e) => setGi(Number(e.target.value))}
                aria-valuetext={`${gain} times the original brightness`}
                style={{ ["--knob-track" as string]: "linear-gradient(90deg,#050505,#3550b8 30%,#c4cac5 55%,#d9b52b 85%,#fff7d6)" }}
              />
            </label>
            <button
              type="button"
              className="text-sm font-semibold underline decoration-rule underline-offset-4 hover:decoration-ink"
              onClick={() => {
                setSi(0)
                setGi(ONE)
              }}
            >
              Reset the photo
            </button>
          </div>

          <div className="mt-10 rounded-2xl border border-rule bg-card p-5">
            <div className="flex items-center gap-3">
              <motion.span
                key={cell.label}
                initial={{ scale: 0.92, opacity: 0 }}
                animate={{ scale: 1, opacity: 1 }}
                className="rounded-md px-3 py-1 text-base font-semibold"
                style={{ background: v.color, color: v.ink }}
              >
                {v.name}
              </motion.span>
              <span className="text-sm text-ink-soft">MediaSentry&apos;s verdict for this exact photo</span>
            </div>
            <ul className="mt-5 space-y-2">
              {data.classes.map((c, k) => (
                <li key={c} className="grid grid-cols-[6rem_1fr_3.2rem] items-center gap-2 text-sm">
                  <span className={c === cell.label ? "font-semibold" : "text-ink-soft"}>{VERDICT[c].name}</span>
                  <span className="h-2 overflow-hidden rounded-full bg-bezel-deep">
                    <span
                      className="block h-full rounded-full transition-[width] duration-200"
                      style={{ width: `${Math.max(0.5, cell.p[k] * 100)}%`, background: VERDICT[c].color }}
                    />
                  </span>
                  <span className="text-right font-mono text-xs tabular-nums text-ink-soft">{(cell.p[k] * 100).toFixed(1)}%</span>
                </li>
              ))}
            </ul>
            <p className="mt-4 text-xs leading-relaxed text-ink-soft">
              Sharpness score (Laplacian variance) <span className="font-mono tabular-nums">{cell.lap.toLocaleString()}</span>,
              average brightness <span className="font-mono tabular-nums">{cell.luma.toFixed(2)}</span>.
            </p>
          </div>
        </div>

        <div className="lg:pt-2">
          <div ref={box} className="relative overflow-hidden rounded-[20px] bg-panel" style={{ aspectRatio: `${data.width} / ${data.height}` }}>
            <img
              src={photoUrl}
              alt="A Chinese temple roof against the sky, changed by the focus and light controls"
              className="block h-full w-full"
              style={{ filter: `blur(${sigma * scale}px) brightness(${gain})`, transform: sigma > 0 ? "scale(1.02)" : undefined }}
            />
          </div>
          <p className="mt-4 text-sm leading-relaxed text-ink-soft">
            The picture is a live preview. The verdict comes from MediaSentry itself: its C++ feature extractor and
            shipped model, run on this photo at each of {data.sigmas.length * data.gains.length} focus and light
            settings.
          </p>
          <p className="mt-3 text-sm leading-relaxed text-ink-soft">
            A single photo has nothing to be compared with, so here MediaSentry relies on what it learned. In a
            video it also compares each frame with its neighbours, which is how it stays right on real footage
            (see below).
          </p>
          <p className="mt-3 text-xs text-ink-soft">
            Photo: &ldquo;china.jpg&rdquo; by{" "}
            <a className="underline" href="https://www.flickr.com/photos/danielbuechele/">danielbuechele</a>,{" "}
            <a className="underline" href="https://creativecommons.org/licenses/by/2.0/">CC BY 2.0</a>, as bundled with
            scikit-learn; blurred and darkened for this demo.
          </p>
        </div>
      </div>
    </section>
  )
}
