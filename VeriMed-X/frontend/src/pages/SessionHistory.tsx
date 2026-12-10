// SessionHistory — list past sessions, click "Open" to re-load a result.

import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { AlertTriangle, Beaker, ChevronRight, Search as SearchIcon, X } from "lucide-react";
import { useSessions } from "@/hooks/useApi";
import { pct, formatMs, timeAgo, shortSessionId } from "@/lib/utils";

export function SessionHistoryPage() {
  const [filter, setFilter] = useState("");
  const { data, isLoading, isError, error } = useSessions(50, 0);

  const filtered = useMemo(() => {
    if (!data) return [];
    const q = filter.trim().toLowerCase();
    if (!q) return data.sessions;
    return data.sessions.filter((s) => s.query.toLowerCase().includes(q));
  }, [data, filter]);

  return (
    <div className="space-y-8">
      <div className="border-2 border-[#3F3F46] bg-[#09090B] p-6 md:p-8">
        <div className="relative">
          <SearchIcon size={18} className="absolute left-0 top-1/2 -translate-y-1/2 text-[#A1A1AA]" />
          <input
            type="text"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder="Filter sessions by query…"
            className="input pl-8 text-xl md:text-2xl font-bold"
          />
          {filter && (
            <button
              onClick={() => setFilter("")}
              className="absolute right-0 top-1/2 -translate-y-1/2 h-11 w-11 flex items-center justify-center text-[#A1A1AA] hover:text-[#DFE104]"
              aria-label="Clear"
            >
              <X size={16} />
            </button>
          )}
        </div>
        <p className="text-xs font-bold uppercase tracking-widest text-[#A1A1AA] mt-4">
          {data ? `${filtered.length} of ${data.total} session${data.total === 1 ? "" : "s"}` : "Loading…"}
        </p>
      </div>

      {isError && (
        <div className="border-2 border-[#ef4444] p-6 text-sm text-[#ef4444]">
          Failed: {(error as Error).message}
        </div>
      )}

      {isLoading && (
        <div className="border-2 border-[#3F3F46] p-8 text-sm font-bold uppercase tracking-widest text-[#A1A1AA]">
          Loading sessions…
        </div>
      )}

      <div className="grid grid-cols-1 gap-px bg-[#3F3F46] border-2 border-[#3F3F46]">
        {filtered.map((s, idx) => (
          <article
            key={s.session_id}
            className="bg-[#09090B] p-6 md:p-8 group hover:bg-[#DFE104] transition-colors duration-300"
          >
            <div className="flex flex-col sm:flex-row sm:items-center gap-6">
              <div className="flex items-start gap-5 flex-1 min-w-0">
                <span
                  aria-hidden="true"
                  className="text-4xl md:text-5xl font-bold leading-none text-[#27272A] group-hover:text-black/30 shrink-0 transition-colors duration-300"
                >
                  {String(idx + 1).padStart(2, "0")}
                </span>
                <div className="w-11 h-11 border-2 border-[#3F3F46] group-hover:border-black text-[#DFE104] group-hover:text-black flex items-center justify-center shrink-0 transition-colors duration-300">
                  <Beaker size={18} />
                </div>
                <div className="flex-1 min-w-0">
                  <p className="text-lg md:text-2xl font-bold tracking-tight text-[#FAFAFA] group-hover:text-black group-hover:translate-x-2 transition-all duration-300 truncate">
                    "{s.query}"
                  </p>
                  <p className="text-xs md:text-sm font-bold uppercase tracking-wider text-[#A1A1AA] group-hover:text-black/80 mt-2 flex flex-wrap items-center gap-2 transition-colors duration-300">
                    <span>{s.claim_count} claim{s.claim_count === 1 ? "" : "s"}</span>
                    <span>·</span>
                    <span>{pct(s.overall_confidence)} confidence</span>
                    <span>·</span>
                    {s.has_conflict ? (
                      <span className="text-[#DFE104] group-hover:text-black inline-flex items-center gap-1">
                        <AlertTriangle size={12} /> Conflict detected
                      </span>
                    ) : (
                      <span className="text-[#22c55e] group-hover:text-black">No conflict</span>
                    )}
                    {s.reflection_count > 0 && (
                      <>
                        <span>·</span>
                        <span className="text-[#DFE104] group-hover:text-black">{s.reflection_count} reflection{s.reflection_count === 1 ? "" : "s"}</span>
                      </>
                    )}
                  </p>
                  <p className="text-xs font-bold uppercase tracking-widest text-[#A1A1AA] group-hover:text-black/70 mt-1.5 transition-colors duration-300">
                    {timeAgo(s.created_at)} · Session: <span>{shortSessionId(s.session_id)}</span> · {formatMs(s.processing_time_ms)}
                  </p>
                </div>
              </div>
              <Link
                to={`/query?session_id=${encodeURIComponent(s.session_id)}`}
                className="inline-flex items-center justify-center gap-2 border-2 border-[#3F3F46] group-hover:border-black group-hover:bg-black group-hover:text-[#DFE104] px-6 h-12 text-xs md:text-sm font-bold uppercase tracking-tighter text-[#FAFAFA] shrink-0 transition-colors duration-300 self-start sm:self-center"
                title="Open this session"
              >
                Open <ChevronRight size={16} />
              </Link>
            </div>
          </article>
        ))}

        {!isLoading && filtered.length === 0 && (
          <div className="bg-[#09090B] p-12 text-center text-sm font-bold uppercase tracking-widest text-[#A1A1AA]">
            {data?.total === 0
              ? "No sessions yet. Run a query to populate the history."
              : "No sessions match this filter."}
          </div>
        )}
      </div>
    </div>
  );
}
