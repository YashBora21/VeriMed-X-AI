// Thin React Query wrappers around the API client. Centralising the
// query keys + defaults here means every consumer shares the same
// cache and refetch behaviour.

import {
  useMutation,
  useQuery,
  useQueryClient,
  type UseMutationResult,
  type UseQueryResult,
} from "@tanstack/react-query";
import { api } from "@/api/client";
import type {
  ClaimSearchResponse,
  HealthResponse,
  MetricsResponse,
  QueryResponse,
  SessionListResponse,
} from "@/types/api";

// ── Query keys (exported so other hooks can invalidate them) ─────
export const qk = {
  health:        ["health"]                                as const,
  metrics:       ["metrics"]                               as const,
  session:       (id: string)        => ["session", id]    as const,
  sessions:      (limit: number, offset: number) =>
                    ["sessions", limit, offset]             as const,
  claimSearch:   (q: string, verdict?: string) =>
                    ["claimSearch", q, verdict ?? ""]       as const,
};

// ── Health ───────────────────────────────────────────────────────
export function useHealth(refetchIntervalMs = 30_000): UseQueryResult<HealthResponse> {
  return useQuery({
    queryKey: qk.health,
    queryFn:  () => api.getHealth(),
    refetchInterval:      refetchIntervalMs,
    refetchIntervalInBackground: false,
    staleTime:            10_000,
  });
}

// ── Metrics (eval dashboard + sources page) ─────────────────────
export function useMetrics(): UseQueryResult<MetricsResponse> {
  return useQuery({
    queryKey: qk.metrics,
    queryFn:  () => api.getMetrics(),
    refetchInterval: 60_000,
  });
}

// ── Run query (mutation — takes 8-14 s) ─────────────────────────
export function useRunQuery(): UseMutationResult<
  QueryResponse,
  Error,
  { query: string; sessionId?: string }
> {
  return useMutation({
    mutationFn: ({ query, sessionId }) => api.runQuery(query, sessionId),
  });
}

// ── Get stored session ──────────────────────────────────────────
export function useSession(
  sessionId: string | null | undefined
): UseQueryResult<QueryResponse> {
  return useQuery({
    queryKey: qk.session(sessionId ?? ""),
    queryFn:  () => api.getSession(sessionId as string),
    enabled:  Boolean(sessionId),
    staleTime: 60_000,
  });
}

// ── List sessions (history page) ────────────────────────────────
export function useSessions(
  limit: number,
  offset: number
): UseQueryResult<SessionListResponse> {
  return useQuery({
    queryKey: qk.sessions(limit, offset),
    queryFn:  () => api.listSessions(limit, offset),
  });
}

// ── Search claim ledger (claim explorer page) ───────────────────
export function useClaimSearch(
  q: string,
  verdict?: string
): UseQueryResult<ClaimSearchResponse> {
  return useQuery({
    queryKey: qk.claimSearch(q, verdict),
    queryFn:  () => api.searchClaims(q, verdict, 50, 0),
    enabled:  q.trim().length > 0,
    staleTime: 30_000,
  });
}

// ── Invalidation helpers ────────────────────────────────────────
export function useInvalidateMetrics() {
  const qc = useQueryClient();
  return () => qc.invalidateQueries({ queryKey: qk.metrics });
}
