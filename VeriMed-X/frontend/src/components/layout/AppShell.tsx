// AppShell — page masthead for inner routes + full-width <Outlet />.

import { Outlet, useLocation } from "react-router-dom";
import { cn } from "@/lib/utils";
import { useHealth, useMetrics } from "@/hooks/useApi";

const TITLES: Record<string, { title: string; subtitle: string; code: string }> = {
  "/":           { title: "Dashboard",        subtitle: "VeriMed-X at a glance",                 code: "00" },
  "/query":      { title: "Medical Query",    subtitle: "Ask and verify a clinical question",    code: "01" },
  "/claims":     { title: "Claim Explorer",   subtitle: "Search the verified claim ledger",      code: "02" },
  "/evaluation": { title: "Evaluation",       subtitle: "System performance and safety",         code: "03" },
  "/history":    { title: "Session History",  subtitle: "Browse past query sessions",            code: "04" },
  "/sources":    { title: "Source Explorer",  subtitle: "Knowledge sources and authority tiers", code: "05" },
  "/system":     { title: "System Monitor",   subtitle: "Live health and latency",               code: "06" },
};

export function AppShell() {
  const location = useLocation();
  const { data: health } = useHealth();
  const { data: metrics } = useMetrics();
  const isHome = location.pathname === "/";
  const meta = TITLES[location.pathname] ?? TITLES["/"];

  const status = health?.status ?? "error";
  const statusClass =
    status === "ok" ? "is-pass" : status === "degraded" ? "is-warn" : "is-fail";
  const statusLabel =
    status === "ok" ? "All OK" : status === "degraded" ? "Degraded" : "Offline";

  if (isHome) {
    return (
      <div className="flex-1 min-w-0">
        <Outlet />
      </div>
    );
  }

  return (
    <div className="flex-1 min-w-0">
      <section
        className="relative overflow-hidden border-b"
        style={{ borderColor: "var(--border)" }}
      >
        <div
          className="glow-accent pointer-events-none absolute -top-40 right-0 h-[420px] w-[520px]"
          aria-hidden="true"
        />
        <div className="shell relative py-12 md:py-20">
          <div className="mb-6 flex flex-wrap items-center justify-between gap-3">
            <span className="eyebrow">
              {meta.code} / Trust through verification
            </span>
            <div className="flex flex-wrap items-center gap-2">
              {metrics && (
                <span className="v-chip">
                  {metrics.total_claims} claims · {metrics.total_sessions} sessions
                </span>
              )}
              <span className={cn("v-chip", statusClass)}>
                <span className="dot" />
                {statusLabel}
              </span>
            </div>
          </div>

          <h1 className="headline text-[clamp(2.5rem,7vw,5.5rem)] leading-[0.9]">
            {meta.title}
          </h1>
          <p className="mt-4 max-w-2xl text-[16px] leading-relaxed text-[var(--text-muted)]">
            {meta.subtitle}
          </p>
        </div>
      </section>

      <main className="shell py-10 md:py-14">
        <Outlet />
      </main>
    </div>
  );
}
