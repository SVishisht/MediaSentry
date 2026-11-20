import { Footer, Header } from "@/components/Chrome"
import { Hero } from "@/components/Hero"
import { TryIt } from "@/components/TryIt"
import { HowItWorks } from "@/components/HowItWorks"
import { Evidence } from "@/components/Evidence"
import { Report } from "@/components/Report"
import { RunIt } from "@/components/RunIt"

export default function App() {
  return (
    <div id="top" className="min-h-screen">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-4 focus:z-50 focus:rounded focus:bg-ink focus:px-3 focus:py-2 focus:text-bezel">
        Skip to content
      </a>
      <Header />
      <main id="main">
        <Hero />
        <TryIt />
        <HowItWorks />
        <Evidence />
        <Report />
        <RunIt />
      </main>
      <Footer />
    </div>
  )
}
