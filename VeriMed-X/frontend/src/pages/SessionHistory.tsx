// SessionHistory — list past sessions in a dense, monospaced table.

import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { AlertTriangle, ArrowUpRight, Search as SearchIcon, X } from "lucide-react";
import { useSessions } from "@/hooks/useApi";
import { cn, pct, formatMs, timeAgo, shortSessionId } from "@/lib/utils";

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
      <div className="card p-5 md:p-6">
        <div className="relative">
          <SearchIcon size={16} className="absolute left-0 top-1/2 -translate-y-1/2 text-[var(--text-muted)]" />
          <input
            type="text"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder="Filter sessions by query…"
            className="input pl-7 text-[20px] font-medium md:text-[22px]"
          />
          {filter && (
            <button
              onClick={() => setFilter("")}
              className="absolute right-0 top-1/2 flex h-9 w-9 -translate-y-1/2 items-center justify-center text-[var(--text-muted)] hover:text-[var(--accent-ink)]"
              aria-label="Clear"
            >
              <X size={15} />
            </button>
          )}
        </div>
        <p className="mono mt-4 text-[11px] uppercase tracking-[0.06em] text-[var(--text-muted)]">
          {data ? `${filtered.length} of ${data.total} session${data.total === 1 ? "" : "s"}` : "Loading…"}
        </p>
      </div>

      {isError && (
        <div className="card p-5 text-[13px]" style={{ borderColor: "var(--danger)", color: "var(--danger)" }}>
          Failed: {(error as Error).message}
        </div>
      )}

      {isLoading && (
        <div className="card p-6 text-[13px] text-[var(--text-muted)]">Loading sessions…</div>
      )}

      <div className="card overflow-hidden">
        <div
          className="hidden grid-cols-[90px_1fr_110px_110px_120px] gap-4 border-b px-5 py-3 md:grid"
          style={{ borderColor: "var(--border)" }}
        >
          <span className="eyebrow">Status</span>
          <span className="eyebrow">Query</span>
          <span className="eyebrow">Claims</span>
          <span className="eyebrow">Latency</span>
          <span className="eyebrow text-right">Session</span>
        </div>

        {filtered.map((s) => (
          <div
            key={s.session_id}
            className="grid grid-cols-1 gap-3 border-b px-5 py-4 transition-colors last:border-b-0 hover:bg-[var(--row-hover)] md:grid-cols-[90px_1fr_110px_110px_120px] md:items-center md:gap-4"
            style={{ borderColor: "var(--border)" }}
          >
            <div className="flex items-center gap-2">
              <span
                className="h-1.5 w-1.5 rounded-full"
                style={{ background: s.has_conflict ? "var(--warn)" : "var(--success)" }}
              />
              <span className={cn("v-chip", s.has_conflict ? "is-warn" : "is-pass")}>
                <span className="dot" />
                {s.has_conflict ? "Conflict" : "Clean"}
              </span>
            </div>

            <div className="min-w-0">
              <Link
                to={`/query?session_id=${encodeURIComponent(s.session_id)}`}
                className="block truncate text-[15px] font-medium text-[var(--text-strong)] hover:text-[var(--accent-ink)]"
              >
                "{s.query}"
              </Link>
              <p className="mono mt-1 text-[10px] uppercase tracking-[0.05em] text-[var(--text-muted)]">
                {timeAgo(s.created_at)} · {pct(s.overall_confidence)} confidence
                {s.reflection_count > 0 && <> · {s.reflection_count} reflection{s.reflection_count === 1 ? "" : "s"}</>}
              </p>
            </div>

            <div className="mono text-[12px] text-[var(--text)]">
              <span className="md:hidden text-[var(--text-muted)]">Claims: </span>{s.claim_count}
            </div>
            <div className="mono text-[12px] text-[var(--text-muted)]">
              <span className="md:hidden">Latency: </span>{formatMs(s.processing_time_ms)}
            </div>
            <div className="flex items-center justify-between gap-2 md:justify-end">
              <span className="mono text-[11px] text-[var(--text-muted)]">{shortSessionId(s.session_id)}</span>
              <Link
                to={`/query?session_id=${encodeURIComponent(s.session_id)}`}
                className="icon-btn h-8 w-8"
                title="Open this session"
              >
                <ArrowUpRight size={14} />
              </Link>
            </div>
          </div>
        ))}

        {!isLoading && filtered.length === 0 && (
          <div className="p-12 text-center text-[13px] text-[var(--text-muted)]">
            {data?.total === 0
              ? "No sessions yet. Run a query to populate the history."
              : "No sessions match this filter."}
          </div>
        )}
      </div>

      {filtered.some((s) => s.has_conflict) && (
        <p className="mono flex items-center gap-2 text-[11px] uppercase tracking-[0.06em] text-[var(--text-muted)]">
          <AlertTriangle size={12} style={{ color: "var(--warn)" }} /> Sessions flagged for evidence conflict
        </p>
      )}
    </div>
  );
}
