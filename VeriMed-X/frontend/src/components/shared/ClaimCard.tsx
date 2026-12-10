// ClaimCard — one claim with verdict, evidence strength, confidence and
// (expandable) reasoning + supporting / contradicting sources.

import { useState } from "react";
import { ChevronDown, ChevronUp } from "lucide-react";
import { VERDICT_COLORS, type VerdictKey } from "@/constants/colors";
import type { ClaimVerdictResponse } from "@/types/api";
import { VerdictBadge } from "./VerdictBadge";
import { ConfidenceBar } from "./ConfidenceBar";
import { SourceChip } from "./SourceChip";

interface Props {
  claim: ClaimVerdictResponse;
  index?: number;
  defaultOpen?: boolean;
}

const STRENGTH_CHIP: Record<string, string> = {
  Strong:   "is-pass",
  Moderate: "is-accent",
  Weak:     "is-fail",
};

export function ClaimCard({ claim, index, defaultOpen = false }: Props) {
  const [open, setOpen] = useState(defaultOpen);
  const cfg = VERDICT_COLORS[claim.verdict as VerdictKey];

  return (
    <div
      className="card mb-4"
      style={{ borderLeft: `2px solid ${cfg.badge}` }}
    >
      <div className="p-5 md:p-6">
        <div className="flex items-start justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <span className="mono text-[11px] uppercase tracking-[0.08em] text-[var(--text-muted)]">
              {claim.claim_id}
              {typeof index === "number" && ` · #${index + 1}`}
            </span>
            <VerdictBadge verdict={claim.verdict} size="sm" />
            <span className={`v-chip ${STRENGTH_CHIP[claim.evidence_strength] ?? "is-warn"}`}>
              <span className="dot" />
              {claim.evidence_strength}
            </span>
            {claim.is_priority && (
              <span className="v-chip is-accent">
                <span className="dot" />
                Safety-critical
              </span>
            )}
          </div>
          <button
            onClick={() => setOpen((v) => !v)}
            className="icon-btn shrink-0"
            aria-label={open ? "Collapse details" : "Expand details"}
          >
            {open ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
          </button>
        </div>

        <p className="mt-4 text-[17px] font-medium leading-snug text-[var(--text-strong)]">
          {claim.claim_text}
        </p>

        <div className="mt-4 max-w-md">
          <ConfidenceBar score={claim.confidence} />
        </div>
      </div>

      {open && (
        <div
          className="space-y-4 border-t p-5 md:p-6"
          style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
        >
          <p className="text-[14px] leading-relaxed text-[var(--text-muted)]">
            <span className="mono mr-2 text-[11px] uppercase tracking-[0.08em] text-[var(--accent-ink)]">
              Reasoning
            </span>
            {claim.reasoning}
          </p>

          {typeof claim.nli_score === "number" && (
            <p className="mono text-[12px] text-[var(--text-muted)]">
              NLI entailment (best chunk):{" "}
              <span className="text-[var(--text-strong)]">
                {(claim.nli_score * 100).toFixed(1)}%
              </span>
            </p>
          )}

          {[...claim.supporting_evidence.map((s) => ({ s, role: "supporting" as const })),
            ...claim.contradicting_evidence.map((s) => ({ s, role: "contradicting" as const }))]
            .filter(({ s }) => s.excerpt)
            .slice(0, 3)
            .map(({ s, role }, i) => (
              <blockquote
                key={i}
                className="border-l-2 pl-4 text-[13px] italic text-[var(--text-muted)]"
                style={{
                  borderColor: role === "supporting" ? "var(--success)" : "var(--danger)",
                }}
              >
                “{s.excerpt}{(s.excerpt?.length ?? 0) >= 300 ? "…" : ""}”
                <span className="font-medium not-italic text-[var(--text)]">
                  {" "}— {s.source_name}{s.year ? ` (${s.year})` : ""}
                </span>
              </blockquote>
            ))}

          {claim.supporting_evidence.length > 0 && (
            <div>
              <p className="eyebrow mb-2">Supporting sources ({claim.supporting_evidence.length})</p>
              <div className="flex flex-wrap gap-1">
                {claim.supporting_evidence.map((s, i) => (
                  <SourceChip key={i} source={s} role="supporting" />
                ))}
              </div>
            </div>
          )}

          {claim.contradicting_evidence.length > 0 && (
            <div>
              <p className="eyebrow mb-2">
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
