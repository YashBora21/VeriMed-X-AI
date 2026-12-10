// ClaimExplorer — search the claim ledger.
// Text search + verdict filter. Click a row to expand reasoning + sources.

import { useEffect, useState } from "react";
import { ChevronDown, ChevronUp, Search as SearchIcon, X } from "lucide-react";
import { useClaimSearch } from "@/hooks/useApi";
import { VerdictBadge } from "@/components/shared/VerdictBadge";
import { ConfidenceBar } from "@/components/shared/ConfidenceBar";
import { SourceChip } from "@/components/shared/SourceChip";
import type { ClaimSearchItem, Verdict } from "@/types/api";
import { pct } from "@/lib/utils";

const VERDICT_FILTERS: Array<{ value: "" | Verdict; label: string }> = [
  { value: "",                    label: "All verdicts" },
  { value: "SUPPORTED",           label: "Supported" },
  { value: "NOT_SUPPORTED",       label: "Not supported" },
  { value: "CONTRADICTED",        label: "Contradicted" },
  { value: "EVIDENCE_INCONCLUSIVE", label: "Inconclusive" },
  { value: "INSUFFICIENT_EVIDENCE", label: "Insufficient" },
];

export function ClaimExplorerPage() {
  const [draft, setDraft]     = useState("");
  const [query, setQuery]     = useState("");
  const [verdict, setVerdict] = useState<"" | Verdict>("");

  // Debounce text input by 350ms so we don't spam /claims/search on every keystroke.
  useEffect(() => {
    const id = setTimeout(() => setQuery(draft.trim()), 350);
    return () => clearTimeout(id);
  }, [draft]);

  const { data, isFetching, isError, error } = useClaimSearch(query, verdict || undefined);

  return (
    <div className="space-y-4">
      <div className="card p-4 flex flex-col md:flex-row gap-3">
        <div className="flex-1 relative">
          <SearchIcon size={16} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-400" />
          <input
            type="text"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            placeholder="Search claims (e.g. 'metformin', 'aspirin dengue')…"
            className="input pl-9"
          />
          {draft && (
            <button
              onClick={() => setDraft("")}
              className="absolute right-2 top-1/2 -translate-y-1/2 text-slate-400 hover:text-slate-600 p-1"
              aria-label="Clear"
            >
              <X size={14} />
            </button>
          )}
        </div>
        <select
          className="input md:w-56"
          value={verdict}
          onChange={(e) => setVerdict(e.target.value as "" | Verdict)}
        >
          {VERDICT_FILTERS.map((v) => <option key={v.value} value={v.value}>{v.label}</option>)}
        </select>
      </div>

      {/* Results meta */}
      <div className="text-sm text-slate-500">
        {isFetching ? (
          <>Searching…</>
        ) : isError ? (
          <span className="text-red-600">Search failed: {(error as Error)?.message}</span>
        ) : query.length === 0 ? (
          <>Type a query to search the claim ledger (text + semantic).</>
        ) : data ? (
          <>
            <span className="font-semibold text-slate-700">{data.total}</span> claim{data.total === 1 ? "" : "s"} found
            {data.query && <> for <span className="font-semibold text-slate-700">"{data.query}"</span></>}
            {verdict && <> · verdict: <span className="font-semibold text-slate-700">{verdict}</span></>}
          </>
        ) : null}
      </div>

      {/* Results list */}
      <div className="space-y-2">
        {data?.claims.map((c) => <ClaimRow key={c.claim_id} item={c} />)}
      </div>
    </div>
  );
}

function ClaimRow({ item }: { item: ClaimSearchItem }) {
  const [open, setOpen] = useState(false);

  return (
    <div className="card overflow-hidden">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="w-full px-4 py-3 text-left flex items-start gap-3 hover:bg-slate-50"
      >
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2 flex-wrap">
            <span className="text-xs font-bold text-slate-400">{item.claim_id}</span>
            <VerdictBadge verdict={item.verdict} size="sm" />
            <span className="text-xs text-slate-400">
              Confidence: {pct(item.confidence)}
              {item.is_priority && <span className="ml-1.5 text-rose-600 font-semibold">· priority</span>}
            </span>
            {item.similarity != null && (
              <span className="text-[10px] text-slate-400">sim {item.similarity.toFixed(2)}</span>
            )}
          </div>
          <p className="mt-1.5 text-sm text-slate-700">{item.claim_text}</p>
          <p className="mt-1 text-[11px] text-slate-400">
            From session: {item.session_id.slice(0, 8)}… — "{((item as any).source_query ?? item.query ?? "").length > 80 ? ((item as any).source_query ?? item.query ?? "").slice(0, 80) + "…" : ((item as any).source_query ?? item.query ?? "")}"
          </p>
          <div className="mt-2 max-w-xs">
            <ConfidenceBar score={item.confidence} showLabel={false} />
          </div>
        </div>
        <div className="text-slate-400 shrink-0 mt-1">
          {open ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
        </div>
      </button>

      {open && (
        <div className="border-t border-slate-100 bg-slate-50 px-4 py-3 space-y-2">
          <p className="text-sm text-slate-600">
            <span className="font-semibold text-slate-800">Reasoning: </span>
            {item.reasoning}
          </p>
          {item.supporting_evidence.length > 0 && (
            <div>
              <p className="text-xs font-semibold text-slate-500 mb-1">Supporting sources</p>
              <div className="flex flex-wrap">
                {item.supporting_evidence.map((s, i) => <SourceChip key={i} source={s} role="supporting" />)}
              </div>
            </div>
          )}
          {item.contradicting_evidence.length > 0 && (
            <div>
              <p className="text-xs font-semibold text-slate-500 mb-1">Contradicting sources</p>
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
