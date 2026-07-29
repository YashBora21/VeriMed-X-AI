// Sidebar — left-rail navigation for all 6 modules + dashboard home.
// Status dot + counts in the footer come from useHealth / useMetrics
// and auto-refresh every 30 s.

import { NavLink, useLocation } from "react-router-dom";
import {
  Activity,
  BarChart3,
  Clock,
  Database,
  History,
  Home,
  Search,
  Stethoscope,
} from "lucide-react";
import { cn } from "@/lib/utils";
import { useHealth, useMetrics } from "@/hooks/useApi";
import { APP_COLORS } from "@/constants/colors";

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
  ok:       "#16a34a",
  degraded: "#d97706",
  error:    "#dc2626",
};

export function Sidebar() {
  const { data: health }  = useHealth();
  const { data: metrics } = useMetrics();
  const location          = useLocation();
  const dotColor          = STATUS_DOT[health?.status ?? "error"] ?? "#dc2626";
  const statusLabel       =
    health?.status === "ok"        ? "All OK" :
    health?.status === "degraded"  ? "Degraded" :
                                     "Offline";

  return (
    <aside
      className="hidden md:flex md:flex-col w-64 shrink-0 text-slate-100"
      style={{
        background: `linear-gradient(180deg, ${APP_COLORS.primary} 0%, #14253d 100%)`,
      }}
    >
      <div className="px-5 py-5 border-b border-white/10">
        <div className="flex items-center gap-2.5">
          <div
            className="w-9 h-9 rounded-lg flex items-center justify-center text-white font-bold"
            style={{ background: APP_COLORS.secondary }}
            aria-hidden
          >
            V
          </div>
          <div>
            <p className="font-semibold tracking-tight text-base leading-none">
              VeriMed-X
            </p>
            <p className="text-[11px] text-slate-300/80 mt-1">v1.0.0 · Trust through Verification</p>
          </div>
        </div>
      </div>

      <nav className="flex-1 px-3 py-4 space-y-0.5 thin-scroll overflow-y-auto">
        {NAV.map(({ to, label, icon: Icon }) => {
          // Active = exact match for "/", prefix match for everything else.
          const active = to === "/" ? location.pathname === "/" : location.pathname.startsWith(to);
          return (
            <NavLink
              key={to}
              to={to}
              className={cn(
                "flex items-center gap-3 px-3 py-2 rounded-lg text-sm font-medium transition",
                active
                  ? "bg-white/10 text-white"
                  : "text-slate-300/90 hover:bg-white/5 hover:text-white",
              )}
            >
              <Icon size={16} className="shrink-0" />
              <span className="truncate">{label}</span>
            </NavLink>
          );
        })}
      </nav>

      <div className="px-4 py-4 border-t border-white/10 text-xs">
        <div className="flex items-center gap-2 mb-2">
          <span
            className="w-2 h-2 rounded-full"
            style={{ background: dotColor }}
            aria-hidden
          />
          <span className="font-semibold text-slate-200">System: {statusLabel}</span>
        </div>
        <p className="text-slate-400">
          {metrics ? (
            <>
              {metrics.total_claims} claims · {metrics.total_sessions} sessions
            </>
          ) : (
            <>Loading metrics…</>
          )}
        </p>
      </div>
    </aside>
  );
}
