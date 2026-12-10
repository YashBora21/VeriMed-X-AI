// Dashboard — Kinetic Typography brutalist landing page with scroll parallax,
// dual linear marquees, hairline-divided grids, and hard color inversions.

import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  Activity,
  BarChart3,
  Database,
  History,
  Search,
  Stethoscope,
  type LucideIcon,
} from "lucide-react";
import { useHealth, useMetrics } from "@/hooks/useApi";
import { pct } from "@/lib/utils";

const MODULES: Array<{
  to: string;
  title: string;
  desc: string;
  icon: LucideIcon;
}> = [
  { to: "/query",      title: "Medical Query",   desc: "Ask and verify any medical question with per-claim NLI checks.",
    icon: Stethoscope },
  { to: "/claims",     title: "Claim Explorer",  desc: "Search all verified claims across every session in the ledger.",
    icon: Search      },
  { to: "/evaluation", title: "Evaluation",      desc: "Faithfulness, safety miss rate, and confidence by verdict.",
    icon: BarChart3   },
  { to: "/history",    title: "Session History", desc: "Re-open any past query — conflicts, claims, and processing time.",
    icon: History     },
  { to: "/sources",    title: "Source Explorer", desc: "PubMed, WHO, ICMR — authority tiers and retrieval frequencies.",
    icon: Database    },
  { to: "/system",     title: "System Monitor",  desc: "Live pipeline, DeBERTa, FAISS, PostgreSQL, and Groq API health.",
    icon: Activity    },
];

function meanConfidence(metrics: ReturnType<typeof useMetrics>["data"]): number {
  if (!metrics) return 0;
  const total = metrics.confidence_by_verdict.reduce((acc, x) => acc + x.n, 0);
  if (total === 0) return 0;
  const weighted = metrics.confidence_by_verdict.reduce(
    (acc, x) => acc + x.mean_confidence * x.n,
    0,
  );
  return weighted / total;
}

export function DashboardPage() {
  const { data: metrics } = useMetrics();
  const { data: health }  = useHealth();
  const avgConf = meanConfidence(metrics);
  const [heroProgress, setHeroProgress] = useState(0);

  // Scroll-triggered scale (1 -> 1.2) and opacity (1 -> 0) across top 0-20% of page
  useEffect(() => {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    let ticking = false;
    const update = () => {
      ticking = false;
      const docHeight = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      const frac = window.scrollY / docHeight;
      setHeroProgress(Math.max(0, Math.min(1, frac / 0.2)));
    };
    const onScroll = () => {
      if (!ticking) {
        ticking = true;
        window.requestAnimationFrame(update);
      }
    };
    update();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  const heroScale = 1 + heroProgress * 0.2;
  const heroOpacity = 1 - heroProgress;

  const statsMarqueeText = `${metrics?.total_claims ?? 0} TOTAL CLAIMS  ✦  ${metrics?.total_sessions ?? 0} TOTAL SESSIONS  ✦  ${pct(avgConf, 1)} AVERAGE CONFIDENCE  ✦  SYSTEM: ${(health?.status ?? "checking…").toUpperCase()}  ✦  `;
  const corpusMarqueeText = "PUBMED · TIER 1  //  WHO · TIER 2  //  ICMR · TIER 3  //  REVIEW ARTICLES · TIER 4  //  DEBERTA-V3-BASE-MNLI-FEVER-ANLI  //  ";

  return (
    <div className="bg-[#09090B] text-[#FAFAFA]">
      {/* ── HERO SECTION ───────────────────────────────────────────────────────────── */}
      <section className="relative min-h-[88vh] border-b-2 border-[#3F3F46] py-20 md:py-32 flex items-center overflow-hidden">
        <span
          aria-hidden="true"
          className="pointer-events-none select-none absolute right-6 bottom-4 text-[8rem] md:text-[14rem] font-bold leading-none text-[#27272A]"
        >
          01
        </span>

        <div
          className="max-w-[95vw] w-full mx-auto relative z-10 origin-left"
          style={{
            transform: `scale(${heroScale.toFixed(3)})`,
            opacity: heroOpacity,
          }}
        >
          <p className="text-xs md:text-sm lg:text-base font-bold uppercase tracking-widest text-[#DFE104] mb-4">
            v1.0.0 · Trust through Verification
          </p>

          <h1 className="text-[clamp(3rem,12vw,14rem)] font-bold uppercase tracking-tighter leading-[0.8] text-[#FAFAFA]">
            VeriMed<span className="text-[#DFE104]">-X</span>
          </h1>

          <p className="mt-8 text-lg md:text-xl lg:text-2xl text-[#A1A1AA] max-w-2xl leading-tight font-medium">
            Trustworthy multi-agent medical literature verification. Every claim is
            decomposed, retrieved, and verified against PubMed, WHO, and ICMR
            sources — with an explicit conflict resolution layer.
          </p>

          <div className="mt-10 flex flex-wrap items-center gap-4">
            <Link to="/query" className="btn-primary">
              Medical Query →
            </Link>
            <Link to="/claims" className="btn-secondary">
              Claim Explorer
            </Link>
          </div>

          <div className="mt-10 inline-flex items-center gap-3 border-2 border-[#3F3F46] px-4 py-2 text-xs md:text-sm font-bold uppercase tracking-widest">
            <span
              className="w-2.5 h-2.5 shrink-0"
              style={{ background: health?.status === "ok" ? "#DFE104" : "#f97316" }}
              aria-hidden="true"
            />
            <span>System: {health?.status ?? "checking…"}</span>
          </div>
        </div>
      </section>

      {/* ── MARQUEE 1: FAST ACID YELLOW STATS MARQUEE (NO GRADIENTS) ─────────────────── */}
      <section className="bg-[#DFE104] text-black border-b-2 border-[#3F3F46] py-6" aria-live="polite">
        <div className="marquee-viewport">
          <div className="marquee-track-fast">
            <span className="text-3xl md:text-5xl font-bold uppercase tracking-tighter whitespace-nowrap px-4">
              {statsMarqueeText}{statsMarqueeText}
            </span>
            <span className="text-3xl md:text-5xl font-bold uppercase tracking-tighter whitespace-nowrap px-4" aria-hidden="true">
              {statsMarqueeText}{statsMarqueeText}
            </span>
          </div>
        </div>
      </section>

      {/* ── QUICK STATS HAIRLINE GRID ────────────────────────────────────────────────── */}
      <section className="py-24 md:py-32 border-b-2 border-[#3F3F46]">
        <div className="max-w-[95vw] mx-auto">
          <p className="text-xs md:text-sm font-bold uppercase tracking-widest text-[#DFE104] mb-3">
            02 // Live Ledger
          </p>
          <h2 className="text-5xl md:text-7xl lg:text-8xl font-bold uppercase tracking-tighter leading-none mb-12">
            Quick stats
          </h2>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-px bg-[#3F3F46] border-2 border-[#3F3F46]">
            <StatCard num="01" label="Total claims"       value={metrics?.total_claims  ?? 0} />
            <StatCard num="02" label="Total sessions"     value={metrics?.total_sessions ?? 0} />
            <StatCard num="03" label="Average confidence" value={pct(avgConf, 1)} />
          </div>
        </div>
      </section>

      {/* ── MODULES BRUTALIST GRID ───────────────────────────────────────────────────── */}
      <section className="py-24 md:py-32 border-b-2 border-[#3F3F46]">
        <div className="max-w-[95vw] mx-auto">
          <p className="text-xs md:text-sm font-bold uppercase tracking-widest text-[#DFE104] mb-3">
            03 // Architecture
          </p>
          <h2 className="text-[clamp(2.5rem,8vw,6rem)] font-bold uppercase tracking-tighter leading-none mb-12">
            Modules
          </h2>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-px bg-[#3F3F46] border-2 border-[#3F3F46]">
            {MODULES.map((m, idx) => {
              const Icon = m.icon;
              const num = String(idx + 1).padStart(2, "0");
              return (
                <Link
                  key={m.to}
                  to={m.to}
                  className="bg-[#09090B] p-8 md:p-12 group flex flex-col justify-between transition-colors duration-300 hover:bg-[#DFE104]"
                >
                  <div>
                    <div className="flex items-start justify-between gap-4">
                      <span
                        aria-hidden="true"
                        className="text-[6rem] md:text-[7.5rem] font-bold leading-none text-[#27272A] group-hover:text-black/25 transition-colors duration-300"
                      >
                        {num}
                      </span>
                      <div className="h-11 w-11 border-2 border-[#3F3F46] group-hover:border-black flex items-center justify-center text-[#DFE104] group-hover:text-black transition-colors duration-300 shrink-0">
                        <Icon size={20} />
                      </div>
                    </div>

                    <h3 className="mt-6 text-2xl md:text-3xl font-bold uppercase tracking-tighter text-[#FAFAFA] group-hover:text-black group-hover:translate-x-2 transition-all duration-300">
                      {m.title}
                    </h3>
                    <p className="mt-3 text-lg md:text-xl text-[#A1A1AA] group-hover:text-black/80 leading-tight transition-colors duration-300">
                      {m.desc}
                    </p>
                  </div>

                  <span className="mt-8 inline-block text-sm font-bold uppercase tracking-widest text-[#DFE104] group-hover:text-black transition-colors duration-300">
                    Open →
                  </span>
                </Link>
              );
            })}
          </div>
        </div>
      </section>

      {/* ── MARQUEE 2: SLOWER TECHNICAL CORPUS MARQUEE ───────────────────────────────── */}
      <section className="bg-[#09090B] border-b-2 border-[#3F3F46] py-8">
        <div className="marquee-viewport">
          <div className="marquee-track-slow">
            <span className="text-2xl md:text-4xl font-bold uppercase tracking-tighter text-[#A1A1AA] whitespace-nowrap px-4">
              {corpusMarqueeText}{corpusMarqueeText}
            </span>
            <span className="text-2xl md:text-4xl font-bold uppercase tracking-tighter text-[#A1A1AA] whitespace-nowrap px-4" aria-hidden="true">
              {corpusMarqueeText}{corpusMarqueeText}
            </span>
          </div>
        </div>
      </section>

      {/* ── ACID YELLOW FOOTER / CLOSE BAND ──────────────────────────────────────────── */}
      <section className="bg-[#DFE104] text-black py-24 md:py-32">
        <div className="max-w-[95vw] mx-auto flex flex-col lg:flex-row lg:items-end justify-between gap-10">
          <div>
            <p className="text-xs md:text-sm font-bold uppercase tracking-widest mb-3">
              v1.0.0 · Trust through Verification
            </p>
            <h2 className="text-[clamp(3rem,10vw,9rem)] font-bold uppercase tracking-tighter leading-[0.85]">
              VeriMed-X
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-4">
            <Link
              to="/query"
              className="inline-flex items-center justify-center bg-black text-[#DFE104] h-14 px-8 text-sm md:text-base font-bold uppercase tracking-tighter hover:scale-105 active:scale-95 transition-all duration-300"
            >
              Medical Query →
            </Link>
            <Link
              to="/system"
              className="inline-flex items-center justify-center border-2 border-black text-black h-14 px-8 text-sm md:text-base font-bold uppercase tracking-tighter hover:bg-black hover:text-[#DFE104] transition-colors duration-300"
            >
              System Monitor
            </Link>
          </div>
        </div>
      </section>
    </div>
  );
}

function StatCard({ num, label, value }: { num: string; label: string; value: string | number }) {
  return (
    <div className="bg-[#09090B] p-8 md:p-12 group hover:bg-[#DFE104] transition-colors duration-300 relative overflow-hidden">
      <span
        aria-hidden="true"
        className="block text-[6rem] md:text-[8rem] font-bold leading-none text-[#27272A] group-hover:text-black/25 transition-colors duration-300"
      >
        {num}
      </span>
      <p className="mt-4 text-xs md:text-sm font-bold uppercase tracking-widest text-[#A1A1AA] group-hover:text-black transition-colors duration-300">
        {label}
      </p>
      <p className="mt-2 text-5xl md:text-7xl font-bold tracking-tighter text-[#FAFAFA] group-hover:text-black transition-colors duration-300">
        {value}
      </p>
    </div>
  );
}
