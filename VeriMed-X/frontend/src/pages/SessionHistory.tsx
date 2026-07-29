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
    <div className="space-y-4">
      <div className="card p-4">
        <div className="relative">
          <SearchIcon size={16} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-400" />
          <input
            type="text"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder="Filter sessions by query…"
            className="input pl-9"
          />
          {filter && (
            <button
              onClick={() => setFilter("")}
              className="absolute right-2 top-1/2 -translate-y-1/2 text-slate-400 hover:text-slate-600 p-1"
              aria-label="Clear"
            >
              <X size={14} />
            </button>
          )}
        </div>
        <p className="text-xs text-slate-500 mt-2">
          {data ? `${filtered.length} of ${data.total} session${data.total === 1 ? "" : "s"}` : "Loading…"}
        </p>
      </div>

      {isError && (
        <div className="card p-4 text-sm text-red-700">Failed: {(error as Error).message}</div>
      )}

      {isLoading && <div className="card p-6 text-sm text-slate-500">Loading sessions…</div>}

      <div className="space-y-2">
        {filtered.map((s) => (
          <article key={s.session_id} className="card p-4 card-hover">
            <div className="flex items-start gap-3">
              <div className="w-9 h-9 rounded-lg bg-blue-50 text-blue-700 flex items-center justify-center shrink-0">
                <Beaker size={18} />
              </div>
              <div className="flex-1 min-w-0">
                <p className="text-sm font-semibold text-slate-900 truncate">"{s.query}"</p>
                <p className="text-xs text-slate-500 mt-1 flex flex-wrap items-center gap-2">
                  <span>{s.claim_count} claim{s.claim_count === 1 ? "" : "s"}</span>
                  <span>·</span>
                  <span>{pct(s.overall_confidence)} confidence</span>
                  <span>·</span>
                  {s.has_conflict ? (
                    <span className="text-amber-700 font-semibold inline-flex items-center gap-1">
                      <AlertTriangle size={12} /> Conflict detected
                    </span>
                  ) : (
                    <span className="text-emerald-700 font-semibold">No conflict</span>
                  )}
                  {s.reflection_count > 0 && (
                    <>
                      <span>·</span>
                      <span className="text-violet-700 font-semibold">{s.reflection_count} reflection{s.reflection_count === 1 ? "" : "s"}</span>
                    </>
                  )}
                </p>
                <p className="text-[11px] text-slate-400 mt-1">
                  {timeAgo(s.created_at)} · Session: <span className="font-mono">{shortSessionId(s.session_id)}</span> · {formatMs(s.processing_time_ms)}
                </p>
              </div>
              <Link
                to={`/query?session_id=${encodeURIComponent(s.session_id)}`}
                className="btn-secondary"
                title="Open this session"
              >
                Open <ChevronRight size={14} />
              </Link>
            </div>
          </article>
        ))}

        {!isLoading && filtered.length === 0 && (
          <div className="card p-8 text-center text-sm text-slate-500">
            {data?.total === 0
              ? "No sessions yet. Run a query to populate the history."
              : "No sessions match this filter."}
          </div>
        )}
      </div>
    </div>
  );
}
