// VerdictBadge — small coloured pill showing a verdict.
// The label and icon are looked up from VERDICT_COLORS so the brief's
// colour palette stays in one place.

import { VERDICT_COLORS, type VerdictKey } from "@/constants/colors";
import type { Verdict } from "@/types/api";
import { cn } from "@/lib/utils";

interface Props {
  verdict: Verdict;
  size?: "sm" | "md";
  className?: string;
}

export function VerdictBadge({ verdict, size = "md", className }: Props) {
  const cfg = VERDICT_COLORS[verdict as VerdictKey];
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 rounded-none font-bold uppercase tracking-wider whitespace-nowrap border-2",
        size === "sm" ? "px-2 py-0.5 text-xs" : "px-3 py-1 text-sm",
        className,
      )}
      style={{
        background: "#09090B",
        color: cfg.badge,
        borderColor: cfg.border,
      }}
    >
      <span aria-hidden>{cfg.icon}</span>
      {cfg.label}
    </span>
  );
}
