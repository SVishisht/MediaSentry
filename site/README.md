# MediaSentry landing page

A one-page explainer for MediaSentry, built with React, Tailwind CSS and Motion, with interface
pieces adapted from [Cult UI](https://www.cult-ui.com/) (MIT; see `THIRD_PARTY_NOTICES.md`).
`npm run build` produces **one self-contained file**, `dist/index.html`, with scripts, styles,
fonts and images inlined, so it can be opened from disk or served from anywhere.

```bash
scripts/site.sh            # from the repository root: refresh data from the results, then build
scripts/site.sh --build    # build from the data already in src/data
cd site && npm run dev     # live preview while editing
```

Nothing on the page is typed in by hand. `scripts/build_data.py` reads the repository's result
files and writes `src/data/*.json`:

| page element | source |
|---|---|
| Hero scrubber (frames, labels, scores, planted problems) | `reports/demo_report.json`, `reports/demo_clip.mp4`, `reports/demo_clip.truth.json` from `scripts/demo.sh` |
| "Try to fool it" verdicts | the C++ `extract-features` and `models/model.json`, run on the photo at 176 blur and brightness settings |
| Real-video chart and numbers | `models/real_content*.json`, `models/archive/v2/real_content*.json` |
| Speed, freeze and robustness figures | `bench/results/matrix_720p_every_frame.json`, `models/temporal_metrics.json` |
| Embedded report | `reports/demo_report.html` |

Layout notes: the verdict colours follow broadcast colour bars (one bar per class); type is
Archivo using its width axis, with JetBrains Mono only for timecodes, numbers and commands.
