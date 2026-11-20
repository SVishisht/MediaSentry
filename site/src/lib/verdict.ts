// Plain-language names and colour-bar colours for what MediaSentry reports.
export type ClassName = "usable" | "blurry" | "underexposed" | "overexposed" | "black_frame"

export const VERDICT: Record<ClassName | "freeze", { name: string; short: string; color: string; ink: string }> = {
  usable: { name: "Usable", short: "OK", color: "var(--color-usable)", ink: "#ffffff" },
  blurry: { name: "Blurry", short: "BLURRY", color: "var(--color-blurry)", ink: "#ffffff" },
  underexposed: { name: "Too dark", short: "TOO DARK", color: "var(--color-underexposed)", ink: "#ffffff" },
  overexposed: { name: "Blown out", short: "BLOWN OUT", color: "var(--color-overexposed)", ink: "#121619" },
  black_frame: { name: "Black", short: "BLACK", color: "var(--color-black_frame)", ink: "#ffffff" },
  freeze: { name: "Frozen", short: "FROZEN", color: "var(--color-freeze)", ink: "#121619" },
}

// Raw hex values for canvas drawing (the LightBoard cannot read CSS variables).
export const VERDICT_HEX: Record<ClassName | "freeze", string> = {
  usable: "#3f9d4f",
  blurry: "#b0449a",
  underexposed: "#5a74e0",
  overexposed: "#d9b52b",
  black_frame: "#e8ece9",
  freeze: "#22a3b5",
}

export function timecode(seconds: number): string {
  const m = Math.floor(seconds / 60)
  const s = seconds - m * 60
  return `${String(m).padStart(2, "0")}:${s.toFixed(1).padStart(4, "0")}`
}

export interface TimelineData {
  source: string
  duration: number
  classes: ClassName[]
  frames: { t: number; label: ClassName; p: number[]; black: boolean }[]
  segments: { label: ClassName; start: number; end: number; p: number }[]
  freezes: { start: number; end: number; confidence: number }[]
  black: { start: number; end: number }[]
  truth: { type: string; start: number; end: number }[]
  atlas: { columns: number; tile_width: number; tile_height: number }
  elapsed: number
  threads: number
}

export interface SliderData {
  source: string
  model_version: string
  classes: ClassName[]
  sigmas: number[]
  gains: number[]
  grid: { p: number[]; label: ClassName; lap: number; luma: number }[][]
  width: number
  height: number
}
