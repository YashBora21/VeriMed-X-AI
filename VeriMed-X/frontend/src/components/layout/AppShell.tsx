// AppShell — top bar (title + status pill) + <Outlet /> for the page.
// The Sidebar is the left rail; this is the right-hand content frame.

import { Outlet, useLocation } from "react-router-dom";
import { Activity } from "lucide-react";
import { useHealth } from "@/hooks/useApi";

const TITLES: Record<string, { title: string; subtitle: string }> = {
  "/":           { title: "Dashboard",        subtitle: "VeriMed-X at a glance" },
  "/query":      { title: "Medical Query",    subtitle: "Ask and verify a clinical question" },
  "/claims":     { title: "Claim Explorer",   subtitle: "Search the verified claim ledger" },
  "/evaluation": { title: "Evaluation",       subtitle: "System performance and safety" },
  "/history":    { title: "Session History",  subtitle: "Browse past query sessions" },
  "/sources":    { title: "Source Explorer",  subtitle: "Knowledge sources and authority tiers" },
  "/system":     { title: "System Monitor",   subtitle: "Live health and latency" },
};

const STATUS_DOT: Record<string, string> = { ok: "#16a34a", degraded: "#d97706", error: "#dc2626" };

export function AppShell() {
  const location = useLocation();
  const { data: health } = useHealth();
  const meta = TITLES[location.pathname] ?? TITLES["/"];
  const dotColor = STATUS_DOT[health?.status ?? "error"] ?? "#dc2626";
  const statusLabel =
    health?.status === "ok"        ? "All OK" :
    health?.status === "degraded"  ? "Degraded" :
                                     "Offline";

  return (
    <div className="min-h-screen flex bg-slate-50">
      {/* Sidebar is rendered outside this component (see App.tsx) so
          it can sit next to this main column on desktop. */}

      <div className="flex-1 flex flex-col min-w-0">
        <header className="bg-white border-b border-slate-200 px-6 py-4 flex items-center justify-between">
          <div>
            <h1 className="text-lg font-semibold text-slate-900">{meta.title}</h1>
            <p className="text-xs text-slate-500 mt-0.5">{meta.subtitle}</p>
          </div>
          <div className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-slate-100 text-xs font-semibold text-slate-700">
            <Activity size={14} style={{ color: dotColor }} />
            <span style={{ color: dotColor }}>● {statusLabel}</span>
          </div>
        </header>

        <main className="flex-1 overflow-y-auto thin-scroll">
          <div className="max-w-7xl mx-auto px-6 py-6">
            <Outlet />
          </div>
        </main>
      </div>
    </div>
  );
}
