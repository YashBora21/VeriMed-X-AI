// Header — developer-centric top navigation with geometric brand mark,
// centred nav, theme toggle and a square primary CTA. Collapses into a
// full-screen menu on small screens.

import { useEffect, useState } from "react";
import { NavLink, useLocation } from "react-router-dom";
import {
  Activity,
  ArrowUpRight,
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
import { useHealth } from "@/hooks/useApi";
import { ThemeToggle } from "@/components/theme/ThemeProvider";

const NAV = [
  { to: "/",            label: "Dashboard",       icon: Home        },
  { to: "/query",       label: "Medical Query",   icon: Stethoscope },
  { to: "/claims",      label: "Claims",          icon: Search      },
  { to: "/evaluation",  label: "Evaluation",      icon: BarChart3   },
  { to: "/history",     label: "History",         icon: History     },
  { to: "/sources",     label: "Sources",         icon: Database    },
  { to: "/system",      label: "System",          icon: Activity    },
] as const;

function BrandMark() {
  return (
    <svg width="26" height="26" viewBox="0 0 26 26" fill="none" aria-hidden="true">
      <path
        d="M13 1.5 24.5 13 13 24.5 1.5 13 13 1.5Z"
        stroke="var(--text-strong)"
        strokeWidth="1.4"
      />
      <path d="M13 7 19 13 13 19 7 13 13 7Z" fill="var(--accent)" />
      <path d="M13 2v6M13 18v6M2 13h6M18 13h6" stroke="var(--text-muted)" strokeWidth="1" />
    </svg>
  );
}

export function Sidebar() {
  const { data: health } = useHealth();
  const location = useLocation();
  const [mobileOpen, setMobileOpen] = useState(false);

  const status = health?.status ?? "error";
  const statusClass =
    status === "ok" ? "is-pass" : status === "degraded" ? "is-warn" : "is-fail";
  const statusLabel =
    status === "ok" ? "All systems" : status === "degraded" ? "Degraded" : "Offline";

  useEffect(() => {
    setMobileOpen(false);
  }, [location.pathname]);

  useEffect(() => {
    document.body.style.overflow = mobileOpen ? "hidden" : "";
    return () => {
      document.body.style.overflow = "";
    };
  }, [mobileOpen]);

  const isActive = (to: string) =>
    to === "/" ? location.pathname === "/" : location.pathname.startsWith(to);

  return (
    <>
      <header
        className="sticky top-0 z-50 w-full border-b"
        style={{
          borderColor: "var(--border)",
          background: "color-mix(in srgb, var(--bg) 82%, transparent)",
          backdropFilter: "blur(14px)",
          WebkitBackdropFilter: "blur(14px)",
        }}
      >
        <div className="shell flex h-[72px] items-center justify-between gap-4">
          {/* Brand */}
          <NavLink to="/" className="flex shrink-0 items-center gap-2.5">
            <BrandMark />
            <span className="text-[19px] font-medium tracking-[-0.02em] text-[var(--text-strong)]">
              VeriMed-X
            </span>
            <span className="mono hidden text-[11px] text-[var(--text-muted)] xl:inline">
              v1.0
            </span>
          </NavLink>

          {/* Centre nav */}
          <nav className="hidden items-center gap-1 lg:flex">
            {NAV.map(({ to, label }) => (
              <NavLink
                key={to}
                to={to}
                className={cn(
                  "relative px-3 py-2 text-[15px] transition-colors duration-200",
                  isActive(to)
                    ? "text-[var(--text-strong)]"
                    : "text-[var(--text-muted)] hover:text-[var(--text)]",
                )}
              >
                {label}
                {isActive(to) && (
                  <span
                    className="absolute inset-x-3 -bottom-[1px] h-[2px]"
                    style={{ background: "var(--accent)" }}
                  />
                )}
              </NavLink>
            ))}
          </nav>

          {/* Right cluster */}
          <div className="flex items-center gap-2.5">
            <span className={cn("v-chip hidden md:inline-flex", statusClass)}>
              <span className="dot" />
              {statusLabel}
            </span>
            <ThemeToggle />
            <NavLink to="/query" className="btn-square hidden sm:inline-flex">
              New query
              <ArrowUpRight size={14} />
            </NavLink>
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              className="icon-btn lg:hidden"
              aria-label="Open navigation"
            >
              <Menu size={18} />
            </button>
          </div>
        </div>
      </header>

      {/* Full-screen mobile menu */}
      {mobileOpen && (
        <div
          className="fixed inset-0 z-[100] flex flex-col lg:hidden"
          style={{ background: "var(--bg)" }}
        >
          <div className="flex h-[72px] items-center justify-between border-b px-5"
               style={{ borderColor: "var(--border)" }}>
            <div className="flex items-center gap-2.5">
              <BrandMark />
              <span className="text-[19px] font-medium text-[var(--text-strong)]">VeriMed-X</span>
            </div>
            <button
              type="button"
              onClick={() => setMobileOpen(false)}
              className="icon-btn"
              aria-label="Close navigation"
            >
              <X size={18} />
            </button>
          </div>

          <nav className="flex-1 overflow-y-auto px-5 py-8">
            {NAV.map(({ to, label, icon: Icon }, i) => (
              <NavLink
                key={to}
                to={to}
                onClick={() => setMobileOpen(false)}
                className="flex items-center justify-between border-b py-5"
                style={{ borderColor: "var(--border)" }}
              >
                <span className="flex items-center gap-4">
                  <span className="mono text-[11px] text-[var(--text-muted)]">
                    {String(i + 1).padStart(2, "0")}
                  </span>
                  <span
                    className={cn(
                      "headline text-[28px]",
                      isActive(to) ? "text-[var(--accent-ink)]" : "text-[var(--text-strong)]",
                    )}
                  >
                    {label}
                  </span>
                </span>
                <Icon size={18} className="text-[var(--text-muted)]" />
              </NavLink>
            ))}
          </nav>

          <div className="border-t px-5 py-6" style={{ borderColor: "var(--border)" }}>
            <div className="mb-4 flex items-center justify-between">
              <span className={cn("v-chip", statusClass)}>
                <span className="dot" />
                {statusLabel}
              </span>
              <ThemeToggle />
            </div>
            <NavLink to="/query" className="btn-square w-full" onClick={() => setMobileOpen(false)}>
              New query <ArrowUpRight size={14} />
            </NavLink>
          </div>
        </div>
      )}
    </>
  );
}
