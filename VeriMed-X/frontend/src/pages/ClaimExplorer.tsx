// ClaimExplorer — search the claim ledger. Text + verdict filter.
// Click a row to expand reasoning and sources.

import { useEffect, useState } from "react";
import { ChevronDown, ChevronUp, Search as SearchIcon, X } from "lucide-react";
import { useClaimSearch } from "@/hooks/useApi";
import { VerdictBadge } from "@/components/shared/VerdictBadge";
import { ConfidenceBar } from "@/components/shared/ConfidenceBar";
import { SourceChip } from "@/components/shared/SourceChip";
import type { ClaimSearchItem, Verdict } from "@/types/api";
import { pct } from "@/lib/utils";

const VERDICT_FILTERS: Array<{ value: "" | Verdict; label: string }> = [
  { value: "", label: "All verdicts" },
  { value: "SUPPORTED", label: "Supported" },
  { value: "NOT_SUPPORTED", label: "Not supported" },
  { value: "CONTRADICTED", label: "Contradicted" },
  { value: "EVIDENCE_INCONCLUSIVE", label: "Inconclusive" },
  { value: "INSUFFICIENT_EVIDENCE", label: "Insufficient" },
];

export function ClaimExplorerPage() {
  const [draft, setDraft] = useState("");
  const [query, setQuery] = useState("");
  const [verdict, setVerdict] = useState<"" | Verdict>("");

  useEffect(() => {
    const id = setTimeout(() => setQuery(draft.trim()), 350);
    return () => clearTimeout(id);
  }, [draft]);

  const { data, isFetching, isError, error } = useClaimSearch(query, verdict || undefined);

  return (
    <div className="space-y-8">
      <div className="card flex flex-col items-stretch gap-4 p-5 md:flex-row md:items-center md:p-6">
        <div className="relative flex-1">
          <SearchIcon size={16} className="absolute left-0 top-1/2 -translate-y-1/2 text-[var(--text-muted)]" />
          <input
            type="text"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            placeholder="Search claims (e.g. 'metformin', 'aspirin dengue')…"
            className="input pl-7 text-[20px] font-medium md:text-[22px]"
          />
          {draft && (
            <button
              onClick={() => setDraft("")}
              className="absolute right-0 top-1/2 flex h-9 w-9 -translate-y-1/2 items-center justify-center text-[var(--text-muted)] hover:text-[var(--accent-ink)]"
              aria-label="Clear"
            >
              <X size={15} />
            </button>
          )}
        </div>
        <select
          className="input-box h-[40px] md:w-60"
          value={verdict}
          onChange={(e) => setVerdict(e.target.value as "" | Verdict)}
        >
          {VERDICT_FILTERS.map((v) => <option key={v.value} value={v.value}>{v.label}</option>)}
        </select>
      </div>

      <div className="mono flex items-center justify-between text-[11px] uppercase tracking-[0.06em] text-[var(--text-muted)]">
        <span>
          {isFetching ? (
            "Searching…"
          ) : isError ? (
            <span style={{ color: "var(--danger)" }}>Search failed: {(error as Error)?.message}</span>
          ) : query.length === 0 ? (
            "Type a query to search the claim ledger (text + semantic)."
          ) : data ? (
            <>
              <span style={{ color: "var(--accent-ink)" }}>{data.total}</span> claim
              {data.total === 1 ? "" : "s"} found
              {data.query && <> for <span className="text-[var(--text)]">"{data.query}"</span></>}
              {verdict && <> · verdict: <span className="text-[var(--text)]">{verdict}</span></>}
            </>
          ) : null}
        </span>
        {data && <span>{data.claims.length} shown</span>}
      </div>

      <div className="space-y-3">
        {data?.claims.map((c) => <ClaimRow key={c.claim_id} item={c} />)}
      </div>
    </div>
  );
}

function ClaimRow({ item }: { item: ClaimSearchItem }) {
  const [open, setOpen] = useState(false);

  return (
    <div className="card ring-hover">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-start gap-4 p-5 text-left md:p-6"
      >
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="mono text-[11px] uppercase tracking-[0.06em] text-[var(--text-muted)]">
              {item.claim_id}
            </span>
            <VerdictBadge verdict={item.verdict} size="sm" />
            <span className="v-chip">
              <span className="dot" />
              {pct(item.confidence)}
            </span>
            {item.is_priority && (
              <span className="v-chip is-accent">
                <span className="dot" />
                Priority
              </span>
            )}
            {item.similarity != null && (
              <span className="mono text-[10px] uppercase text-[var(--text-faint)]">
                sim {item.similarity.toFixed(2)}
              </span>
            )}
          </div>
          <p className="mt-3 text-[16px] font-medium leading-snug text-[var(--text-strong)]">
            {item.claim_text}
          </p>
          <p className="mono mt-2 text-[11px] text-[var(--text-muted)]">
            From session: {item.session_id.slice(0, 8)}… — "{item.query.length > 80 ? item.query.slice(0, 80) + "…" : item.query}"
          </p>
          <div className="mt-3 max-w-xs">
            <ConfidenceBar score={item.confidence} showLabel={false} />
          </div>
        </div>
        <div className="mt-1 shrink-0 text-[var(--text-muted)]">
          {open ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
        </div>
      </button>

      {open && (
        <div
          className="space-y-4 border-t p-5 md:p-6"
          style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
        >
          <p className="text-[14px] leading-relaxed text-[var(--text-muted)]">
            <span className="mono mr-2 text-[11px] uppercase tracking-[0.08em] text-[var(--accent-ink)]">
              Reasoning
            </span>
            {item.reasoning}
          </p>
          {item.supporting_evidence.length > 0 && (
            <div>
              <p className="eyebrow mb-2">Supporting sources</p>
              <div className="flex flex-wrap">
                {item.supporting_evidence.map((s, i) => <SourceChip key={i} source={s} role="supporting" />)}
              </div>
            </div>
          )}
          {item.contradicting_evidence.length > 0 && (
            <div>
              <p className="eyebrow mb-2">Contradicting sources</p>
              <div className="flex flex-wrap">
                {item.contradicting_evidence.map((s, i) => <SourceChip key={i} source={s} role="contradicting" />)}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
