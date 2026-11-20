import { DirectionAwareTabs } from "@/components/cult/direction-aware-tabs"

const PLAIN: [string, string][] = [
  ["Open the video", "Any common video file, read on your own computer. Nothing is uploaded anywhere."],
  ["Take five pictures a second", "Like flipping through a flipbook instead of watching every frame, which is plenty to catch problems that last a moment."],
  ["Measure each picture", "Ten numbers per picture: how crisp the edges are, how bright it is, how much of it is pure black or pure white."],
  ["Ask a small trained model", "It turns those ten numbers into a verdict: usable, blurry, too dark, blown out or black."],
  ["Compare with the neighbours", "A frame much softer than the frames around it is blurry. A run of pictures that never change is a freeze."],
  ["Write it down", "A report that says what went wrong and exactly when, as a data file for tools and as a page for people."],
]

const ENGINEER: [string, string][] = [
  ["Decode", "libavformat and libavcodec behind RAII wrappers; timestamps from best_effort_timestamp, so variable frame rate is handled; optional VideoToolbox on macOS with software fallback."],
  ["Sample and scale", "A timestamp sampler (5 fps by default) and one fused sws_scale call straight to 8-bit luma at 640 px, colour range and rotation handled."],
  ["Extract features", "features/v2: Laplacian variance, Tenengrad, luma mean and spread, dark, bright, black and clipped fractions, Canny edge density, entropy. The training set is built by the same C++ code."],
  ["Classify", "Multinomial logistic regression trained in scikit-learn, exported as versioned JSON and run in C++ with a stable softmax; 5.6e-16 from scikit-learn on 265 cases."],
  ["Look across time", "A relative blur check over a ±10 s window, freeze detection on 64x36 signatures with a confidence and a static-scene warning, segments with hysteresis. Done after a reorder buffer, so 1 or 8 threads give identical reports."],
  ["Report", "Schema-validated JSON (mediasentry.report/1) written atomically, plus a static HTML page with an SVG timeline. Exit codes say what failed."],
]

function Steps({ items }: { items: [string, string][] }) {
  return (
    <ol className="grid gap-x-10 gap-y-8 p-6 sm:grid-cols-2 sm:p-8 lg:grid-cols-3">
      {items.map(([title, body], i) => (
        <li key={title} className="grid grid-cols-[2.2rem_1fr] gap-x-3">
          <span className="type-heading pt-[2px] text-2xl tabular-nums text-ink-soft" aria-hidden="true">
            {i + 1}
          </span>
          <div>
            <h3 className="text-lg font-semibold leading-snug">{title}</h3>
            <p className="mt-2 text-[0.98rem] leading-relaxed text-ink-soft">{body}</p>
          </div>
        </li>
      ))}
    </ol>
  )
}

export function HowItWorks() {
  return (
    <section id="how" className="border-b border-rule bg-bezel-deep/60" aria-labelledby="how-title">
      <div className="mx-auto max-w-[1180px] px-5 py-20 sm:px-8">
        <h2 id="how-title" className="type-heading text-[clamp(2rem,4.4vw,3.2rem)]">
          Six steps, every frame.
        </h2>
        <p className="prose-measure mt-5 text-[1.08rem] leading-[1.6] text-ink-soft">
          The same six steps run on every video. Pick how much detail you want.
        </p>
        <div className="mt-10 rounded-[22px] border border-rule bg-card">
          <DirectionAwareTabs
            className="mt-6 bg-panel"
            tabs={[
              { id: 0, label: "In plain words", content: <Steps items={PLAIN} /> },
              { id: 1, label: "For engineers", content: <Steps items={ENGINEER} /> },
            ]}
          />
        </div>
      </div>
    </section>
  )
}
