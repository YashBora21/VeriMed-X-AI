// AppShell — brutalist high-contrast page masthead + full-width <Outlet />.

import { Outlet, useLocation } from "react-router-dom";
import { Activity } from "lucide-react";
import { useHealth, useMetrics } from "@/hooks/useApi";

const TITLES: Record<string, { title: string; subtitle: string; code: string }> = {
  "/":           { title: "Dashboard",        subtitle: "VeriMed-X at a glance",                code: "00" },
  "/query":      { title: "Medical Query",    subtitle: "Ask and verify a clinical question",   code: "01" },
  "/claims":     { title: "Claim Explorer",   subtitle: "Search the verified claim ledger",     code: "02" },
  "/evaluation": { title: "Evaluation",       subtitle: "System performance and safety",        code: "03" },
  "/history":    { title: "Session History",  subtitle: "Browse past query sessions",           code: "04" },
  "/sources":    { title: "Source Explorer",  subtitle: "Knowledge sources and authority tiers",code: "05" },
  "/system":     { title: "System Monitor",   subtitle: "Live health and latency",              code: "06" },
};

const STATUS_DOT: Record<string, string> = { ok: "#DFE104", degraded: "#f97316", error: "#ef4444" };

export function AppShell() {
  const location = useLocation();
  const { data: health } = useHealth();
  const { data: metrics } = useMetrics();
  const isHome = location.pathname === "/";
  const meta = TITLES[location.pathname] ?? TITLES["/"];
  const dotColor = STATUS_DOT[health?.status ?? "error"] ?? "#ef4444";
  const statusLabel =
    health?.status === "ok"        ? "All OK" :
    health?.status === "degraded"  ? "Degraded" :
                                     "Offline";

  return (
    <div className="flex-1 flex flex-col min-w-0 bg-[#09090B]">
      {!isHome && (
        <section className="border-b-2 border-[#3F3F46] bg-[#09090B]">
          <div className="max-w-[95vw] mx-auto py-12 md:py-20 relative overflow-hidden">
            <span
              aria-hidden="true"
              className="pointer-events-none select-none absolute right-0 top-1/2 -translate-y-1/2 text-[6rem] md:text-[11rem] font-bold leading-none text-[#27272A]"
            >
              {meta.code}
            </span>

            <div className="relative z-10 flex flex-wrap items-center justify-between gap-4 mb-6">
              <span className="text-xs md:text-sm font-bold uppercase tracking-widest text-[#DFE104]">
                {meta.code} // Trust through Verification
              </span>
              <div className="flex items-center gap-4 text-xs font-bold uppercase tracking-wider">
                {metrics && (
                  <span className="hidden sm:inline text-[#A1A1AA]">
                    {metrics.total_claims} claims · {metrics.total_sessions} sessions
                  </span>
                )}
                <span className="inline-flex items-center gap-2 border-2 border-[#3F3F46] px-3 py-1.5 text-[#FAFAFA]">
                  <Activity size={14} style={{ color: dotColor }} />
                  <span style={{ color: dotColor }}>● {statusLabel}</span>
                </span>
              </div>
            </div>

            <h1 className="relative z-10 text-5xl md:text-7xl lg:text-8xl font-bold uppercase tracking-tighter leading-[0.85] text-[#FAFAFA]">
              {meta.title}
            </h1>
            <p className="relative z-10 mt-4 text-lg md:text-xl text-[#A1A1AA] max-w-2xl leading-tight">
              {meta.subtitle}
            </p>
          </div>
        </section>
      )}

      <main className="flex-1">
        {isHome ? (
          <Outlet />
        ) : (
          <div className="max-w-[95vw] mx-auto py-12 md:py-20">
            <Outlet />
          </div>
        )}
      </main>
    </div>
  );
}
