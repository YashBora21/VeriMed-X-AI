// ClaimCard — one claim with its verdict, evidence strength, confidence,
// and (expandable) reasoning + supporting/contradicting sources.

import { useState } from "react";
import { ChevronDown, ChevronUp } from "lucide-react";
import { VERDICT_COLORS, type VerdictKey } from "@/constants/colors";
import type { ClaimVerdictResponse } from "@/types/api";
import { cn } from "@/lib/utils";
import { VerdictBadge } from "./VerdictBadge";
import { ConfidenceBar } from "./ConfidenceBar";
import { SourceChip } from "./SourceChip";

interface Props {
  claim: ClaimVerdictResponse;
  index?: number;
  defaultOpen?: boolean;
}

const STRENGTH_ICON: Record<string, string> = {
  Strong:   "🟢",
  Moderate: "🟡",
  Weak:     "🔴",
};

export function ClaimCard({ claim, index, defaultOpen = false }: Props) {
  const [open, setOpen] = useState(defaultOpen);
  const cfg = VERDICT_COLORS[claim.verdict as VerdictKey];

  return (
    <div
      className={cn(
        "bg-white border border-slate-200 rounded-xl overflow-hidden shadow-sm mb-3",
        "transition-shadow hover:shadow-md",
      )}
      style={{ borderLeft: `4px solid ${cfg.badge}` }}
    >
      <div className="px-5 pt-4 pb-3">
        <div className="flex items-start justify-between gap-3">
          <div className="flex items-center gap-2 flex-wrap">
            <span className="text-xs font-bold text-slate-400 shrink-0">
              {claim.claim_id}
              {typeof index === "number" && ` · #${index + 1}`}
            </span>
            <VerdictBadge verdict={claim.verdict} size="sm" />
            <span className="text-xs text-slate-500">
              {STRENGTH_ICON[claim.evidence_strength] ?? "⚪"} {claim.evidence_strength} evidence
            </span>
          </div>
          <button
            onClick={() => setOpen((v) => !v)}
            className="text-slate-400 hover:text-slate-600 shrink-0 p-1 -m-1"
            aria-label={open ? "Collapse details" : "Expand details"}
          >
            {open ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
          </button>
        </div>

        <p className="mt-2.5 text-sm text-slate-700 leading-relaxed">
          {claim.claim_text}
        </p>

        <div className="mt-3">
          <ConfidenceBar score={claim.confidence} />
        </div>
      </div>

      {open && (
        <div className="border-t border-slate-100 bg-slate-50 px-5 py-4 space-y-3">
          <p className="text-sm text-slate-600">
            <span className="font-semibold text-slate-800">Reasoning: </span>
            {claim.reasoning}
          </p>

          {claim.supporting_evidence.length > 0 && (
            <div>
              <p className="text-xs font-semibold text-slate-500 mb-1.5">
                Supporting sources ({claim.supporting_evidence.length})
              </p>
              <div className="flex flex-wrap gap-1">
                {claim.supporting_evidence.map((s, i) => (
                  <SourceChip key={i} source={s} role="supporting" />
                ))}
              </div>
            </div>
          )}

          {claim.contradicting_evidence.length > 0 && (
            <div>
              <p className="text-xs font-semibold text-slate-500 mb-1.5">
                Contradicting sources ({claim.contradicting_evidence.length})
              </p>
              <div className="flex flex-wrap gap-1">
                {claim.contradicting_evidence.map((s, i) => (
                  <SourceChip key={i} source={s} role="contradicting" />
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
