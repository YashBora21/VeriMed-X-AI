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
        "bg-[#09090B] border-2 border-[#3F3F46] rounded-none mb-4 transition-colors duration-300 hover:border-[#DFE104]",
      )}
      style={{ borderLeft: `6px solid ${cfg.badge}` }}
    >
      <div className="p-6 md:p-8">
        <div className="flex items-start justify-between gap-3">
          <div className="flex items-center gap-3 flex-wrap">
            <span className="text-xs md:text-sm font-bold uppercase tracking-widest text-[#A1A1AA] shrink-0">
              {claim.claim_id}
              {typeof index === "number" && ` · #${index + 1}`}
            </span>
            <VerdictBadge verdict={claim.verdict} size="sm" />
            <span className="text-xs font-bold uppercase tracking-wider text-[#A1A1AA]">
              {STRENGTH_ICON[claim.evidence_strength] ?? "⚪"} {claim.evidence_strength} evidence
            </span>
            {claim.is_priority && (
              <span className="text-xs font-bold uppercase tracking-wider text-black bg-[#DFE104] px-2 py-0.5">
                Safety-critical
              </span>
            )}
          </div>
          <button
            onClick={() => setOpen((v) => !v)}
            className="h-11 w-11 border-2 border-[#3F3F46] flex items-center justify-center text-[#FAFAFA] hover:bg-[#DFE104] hover:text-black hover:border-[#DFE104] shrink-0 transition-colors duration-300"
            aria-label={open ? "Collapse details" : "Expand details"}
          >
            {open ? <ChevronUp size={18} /> : <ChevronDown size={18} />}
          </button>
        </div>

        <p className="mt-4 text-lg md:text-xl font-medium text-[#FAFAFA] leading-tight">
          {claim.claim_text}
        </p>

        <div className="mt-4 max-w-md">
          <ConfidenceBar score={claim.confidence} />
        </div>
      </div>

      {open && (
        <div className="border-t-2 border-[#3F3F46] bg-[#27272A]/40 p-6 md:p-8 space-y-4">
          <p className="text-base text-[#A1A1AA] leading-tight">
            <span className="font-bold uppercase text-xs tracking-widest text-[#DFE104] mr-2">Reasoning:</span>
            {claim.reasoning}
          </p>

          {typeof claim.nli_score === "number" && (
            <p className="text-xs font-bold uppercase tracking-wider text-[#A1A1AA]">
              <span className="text-[#FAFAFA]">NLI entailment (best chunk): </span>
              {(claim.nli_score * 100).toFixed(1)}%
            </p>
          )}

          {[...claim.supporting_evidence.map((s) => ({ s, role: "supporting" as const })),
            ...claim.contradicting_evidence.map((s) => ({ s, role: "contradicting" as const }))]
            .filter(({ s }) => s.excerpt)
            .slice(0, 3)
            .map(({ s, role }, i) => (
              <blockquote
                key={i}
                className="text-sm text-[#A1A1AA] border-l-4 pl-4 italic"
                style={{ borderColor: role === "supporting" ? "#22c55e" : "#ef4444" }}
              >
                “{s.excerpt}{(s.excerpt?.length ?? 0) >= 300 ? "…" : ""}”
                <span className="not-italic text-[#FAFAFA] font-bold"> — {s.source_name}{s.year ? ` (${s.year})` : ""}</span>
              </blockquote>
            ))}

          {claim.supporting_evidence.length > 0 && (
            <div>
              <p className="text-xs font-bold uppercase tracking-widest text-[#A1A1AA] mb-2">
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
              <p className="text-xs font-bold uppercase tracking-widest text-[#A1A1AA] mb-2">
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
