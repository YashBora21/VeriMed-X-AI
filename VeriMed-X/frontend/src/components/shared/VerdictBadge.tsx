// VerdictBadge — pill status indicator for a claim verdict.

import { VERDICT_COLORS, verdictChipClass, type VerdictKey } from "@/constants/colors";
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
        "v-chip",
        verdictChipClass(verdict),
        size === "sm" ? "text-[11px]" : "",
        className,
      )}
    >
      <span className="dot" style={{ background: cfg.badge }} />
      {cfg.label}
    </span>
  );
}
