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
    <div className="space-y-8">
      <div className="border-2 border-[#3F3F46] bg-[#09090B] p-6 md:p-8 flex flex-col md:flex-row gap-4 items-stretch md:items-center">
        <div className="flex-1 relative">
          <SearchIcon size={18} className="absolute left-0 top-1/2 -translate-y-1/2 text-[#A1A1AA]" />
          <input
            type="text"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            placeholder="Search claims (e.g. 'metformin', 'aspirin dengue')…"
            className="input pl-8 text-xl md:text-2xl font-bold"
          />
          {draft && (
            <button
              onClick={() => setDraft("")}
              className="absolute right-0 top-1/2 -translate-y-1/2 h-11 w-11 flex items-center justify-center text-[#A1A1AA] hover:text-[#DFE104]"
              aria-label="Clear"
            >
              <X size={16} />
            </button>
          )}
        </div>
        <select
          className="input-box md:w-64 h-14"
          value={verdict}
          onChange={(e) => setVerdict(e.target.value as "" | Verdict)}
        >
          {VERDICT_FILTERS.map((v) => <option key={v.value} value={v.value}>{v.label}</option>)}
        </select>
      </div>

      {/* Results meta */}
      <div className="text-sm font-bold uppercase tracking-widest text-[#A1A1AA]">
        {isFetching ? (
          <>Searching…</>
        ) : isError ? (
          <span className="text-[#ef4444]">Search failed: {(error as Error)?.message}</span>
        ) : query.length === 0 ? (
          <>Type a query to search the claim ledger (text + semantic).</>
        ) : data ? (
          <>
            <span className="text-[#DFE104]">{data.total}</span> claim{data.total === 1 ? "" : "s"} found
            {data.query && <> for <span className="text-[#FAFAFA]">"{data.query}"</span></>}
            {verdict && <> · verdict: <span className="text-[#FAFAFA]">{verdict}</span></>}
          </>
        ) : null}
      </div>

      {/* Results list */}
      <div className="space-y-3">
        {data?.claims.map((c) => <ClaimRow key={c.claim_id} item={c} />)}
      </div>
    </div>
  );
}

function ClaimRow({ item }: { item: ClaimSearchItem }) {
  const [open, setOpen] = useState(false);

  return (
    <div className="border-2 border-[#3F3F46] bg-[#09090B] transition-colors duration-300 hover:border-[#DFE104]">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="w-full p-6 md:p-8 text-left flex items-start gap-4 group transition-colors duration-300 hover:bg-[#DFE104]"
      >
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-3 flex-wrap">
            <span className="text-xs font-bold uppercase tracking-widest text-[#A1A1AA] group-hover:text-black">
              {item.claim_id}
            </span>
            <VerdictBadge verdict={item.verdict} size="sm" />
            <span className="text-xs font-bold uppercase tracking-wider text-[#A1A1AA] group-hover:text-black">
              Confidence: {pct(item.confidence)}
              {item.is_priority && <span className="ml-1.5 text-[#DFE104] group-hover:text-black">· priority</span>}
            </span>
            {item.similarity != null && (
              <span className="text-xs font-bold uppercase text-[#A1A1AA] group-hover:text-black">sim {item.similarity.toFixed(2)}</span>
            )}
          </div>
          <p className="mt-3 text-lg md:text-xl font-bold text-[#FAFAFA] group-hover:text-black group-hover:translate-x-2 transition-all duration-300">
            {item.claim_text}
          </p>
          <p className="mt-2 text-xs font-bold uppercase tracking-wider text-[#A1A1AA] group-hover:text-black/75">
            From session: {item.session_id.slice(0, 8)}… — "{item.query.length > 80 ? item.query.slice(0, 80) + "…" : item.query}"
          </p>
          <div className="mt-3 max-w-xs">
            <ConfidenceBar score={item.confidence} showLabel={false} />
          </div>
        </div>
        <div className="text-[#A1A1AA] group-hover:text-black shrink-0 mt-1">
          {open ? <ChevronUp size={18} /> : <ChevronDown size={18} />}
        </div>
      </button>

      {open && (
        <div className="border-t-2 border-[#3F3F46] bg-[#27272A]/40 p-6 md:p-8 space-y-4">
          <p className="text-base text-[#A1A1AA] leading-tight">
            <span className="font-bold uppercase text-xs tracking-widest text-[#DFE104] mr-2">Reasoning:</span>
            {item.reasoning}
          </p>
          {item.supporting_evidence.length > 0 && (
            <div>
              <p className="text-xs font-bold uppercase tracking-widest text-[#A1A1AA] mb-2">Supporting sources</p>
              <div className="flex flex-wrap">
                {item.supporting_evidence.map((s, i) => <SourceChip key={i} source={s} role="supporting" />)}
              </div>
            </div>
          )}
          {item.contradicting_evidence.length > 0 && (
            <div>
              <p className="text-xs font-bold uppercase tracking-widest text-[#A1A1AA] mb-2">Contradicting sources</p>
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
