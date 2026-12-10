// Sidebar — Kinetic Typography brutalist top navigation bar.
// Status dot + counts come from useHealth / useMetrics and auto-refresh every 30 s.

import { useState } from "react";
import { NavLink, useLocation } from "react-router-dom";
import {
  Activity,
  BarChart3,
  Database,
  History,
  Home,
  Menu,
  Search,
  Stethoscope,
  X,
} from "lucide-react";
import { cn } from "@/lib/utils";
import { useHealth, useMetrics } from "@/hooks/useApi";

const NAV = [
  { to: "/",            label: "Dashboard",        icon: Home        },
  { to: "/query",       label: "Medical Query",    icon: Stethoscope },
  { to: "/claims",      label: "Claim Explorer",   icon: Search      },
  { to: "/evaluation",  label: "Evaluation",       icon: BarChart3   },
  { to: "/history",     label: "Session History",  icon: History     },
  { to: "/sources",     label: "Source Explorer",  icon: Database    },
  { to: "/system",      label: "System Monitor",   icon: Activity    },
] as const;

const STATUS_DOT: Record<string, string> = {
  ok:       "#DFE104",
  degraded: "#f97316",
  error:    "#ef4444",
};

export function Sidebar() {
  const { data: health }  = useHealth();
  const { data: metrics } = useMetrics();
  const location          = useLocation();
  const [mobileOpen, setMobileOpen] = useState(false);
  const dotColor          = STATUS_DOT[health?.status ?? "error"] ?? "#ef4444";
  const statusLabel       =
    health?.status === "ok"        ? "All OK" :
    health?.status === "degraded"  ? "Degraded" :
                                     "Offline";

  return (
    <header className="sticky top-0 z-50 bg-[#09090B] border-b-2 border-[#3F3F46]">
      <div className="max-w-[95vw] mx-auto min-h-[68px] py-2 flex items-center justify-between gap-4">
        {/* Left: Brand lockup */}
        <NavLink
          to="/"
          className="flex items-center gap-3 shrink-0 group"
          onClick={() => setMobileOpen(false)}
        >
          <span className="bg-[#DFE104] text-black px-2 py-1 text-xs font-bold uppercase tracking-tighter">
            V-X
          </span>
          <span className="text-lg md:text-xl font-bold uppercase tracking-tighter text-[#FAFAFA] group-hover:text-[#DFE104] transition-colors duration-300">
            VeriMed-X
          </span>
          <span className="hidden xl:inline text-xs font-bold uppercase tracking-widest text-[#A1A1AA]">
            v1.0.0
          </span>
        </NavLink>

        {/* Center/Right: Desktop uppercase nav + live status */}
        <nav className="hidden lg:flex items-center gap-1">
          {NAV.map(({ to, label }) => {
            const active = to === "/" ? location.pathname === "/" : location.pathname.startsWith(to);
            return (
              <NavLink
                key={to}
                to={to}
                className={cn(
                  "px-3 py-2.5 text-xs xl:text-sm font-bold uppercase tracking-tighter whitespace-nowrap transition-colors duration-300",
                  active
                    ? "bg-[#DFE104] text-black"
                    : "text-[#FAFAFA] hover:bg-[#DFE104] hover:text-black",
                )}
              >
                {label}
              </NavLink>
            );
          })}
        </nav>

        <div className="hidden xl:flex items-center gap-3 border-l-2 border-[#3F3F46] pl-4 text-xs font-bold uppercase tracking-wider shrink-0">
          <span className="w-2.5 h-2.5 shrink-0" style={{ background: dotColor }} aria-hidden />
          <span className="text-[#FAFAFA]">System: {statusLabel}</span>
          <span className="text-[#3F3F46]">/</span>
          <span className="text-[#A1A1AA]">
            {metrics ? `${metrics.total_claims} claims · ${metrics.total_sessions} sessions` : "Loading metrics…"}
          </span>
        </div>

        {/* Mobile menu toggle (44px+ target) */}
        <button
          type="button"
          onClick={() => setMobileOpen((v) => !v)}
          className="lg:hidden h-11 w-11 border-2 border-[#3F3F46] flex items-center justify-center text-[#FAFAFA] hover:bg-[#DFE104] hover:text-black hover:border-[#DFE104] transition-colors duration-300"
          aria-label={mobileOpen ? "Close navigation" : "Open navigation"}
        >
          {mobileOpen ? <X size={18} /> : <Menu size={18} />}
        </button>
      </div>

      {/* Mobile navigation drawer */}
      {mobileOpen && (
        <div className="lg:hidden bg-[#09090B] border-t-2 border-[#3F3F46] px-4 py-4 space-y-2">
          {NAV.map(({ to, label, icon: Icon }) => {
            const active = to === "/" ? location.pathname === "/" : location.pathname.startsWith(to);
            return (
              <NavLink
                key={to}
                to={to}
                onClick={() => setMobileOpen(false)}
                className={cn(
                  "flex items-center gap-3 px-4 min-h-[44px] text-sm font-bold uppercase tracking-tighter border-2 transition-colors duration-300",
                  active
                    ? "bg-[#DFE104] border-[#DFE104] text-black"
                    : "border-[#3F3F46] text-[#FAFAFA] hover:bg-[#DFE104] hover:text-black hover:border-[#DFE104]",
                )}
              >
                <Icon size={16} className="shrink-0" />
                <span>{label}</span>
              </NavLink>
            );
          })}
          <div className="pt-3 mt-2 border-t-2 border-[#3F3F46] flex items-center justify-between text-xs font-bold uppercase tracking-wider text-[#A1A1AA]">
            <span className="flex items-center gap-2 text-[#FAFAFA]">
              <span className="w-2.5 h-2.5" style={{ background: dotColor }} aria-hidden />
              System: {statusLabel}
            </span>
            <span>
              {metrics ? `${metrics.total_claims} claims · ${metrics.total_sessions} sessions` : "Loading metrics…"}
            </span>
          </div>
        </div>
      )}
    </header>
  );
}
