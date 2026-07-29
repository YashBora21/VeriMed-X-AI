// VeriMed-X API client.
// All HTTP lives here. The React Query hooks (in /hooks) call these.
//
// Local dev: the Vite proxy (vite.config.ts) forwards /api/* to
// http://localhost:8000, so an empty baseURL is fine. In production
// or when pointing at a remote backend, set VITE_API_URL.

import axios from "axios";
import type {
  ClaimSearchResponse,
  HealthResponse,
  MetricsResponse,
  QueryResponse,
  SessionListResponse,
} from "@/types/api";

const BASE = (import.meta.env.VITE_API_URL ?? "/api/v1").replace(/\/$/, "");

export const http = axios.create({
  baseURL: BASE,
  timeout: 120_000, // pipeline can take 8-14 s
  headers: { "Content-Type": "application/json" },
});

export const api = {
  // Run the full 4-agent pipeline on a medical question.
  runQuery: (query: string, sessionId?: string) =>
    http
      .post<QueryResponse>("/query", { query, session_id: sessionId })
      .then((r) => r.data),

  // Re-fetch a stored pipeline result by session ID.
  getSession: (sessionId: string) =>
    http.get<QueryResponse>(`/query/${sessionId}`).then((r) => r.data),

  // Evaluation dashboard stats.
  getMetrics: () => http.get<MetricsResponse>("/metrics").then((r) => r.data),

  // Service health.
  getHealth: () => http.get<HealthResponse>("/health").then((r) => r.data),

  // Paginated session history.
  listSessions: (limit = 20, offset = 0) =>
    http
      .get<SessionListResponse>("/sessions", { params: { limit, offset } })
      .then((r) => r.data),

  // Hybrid text + semantic search over the claim ledger.
  searchClaims: (q: string, verdict?: string, limit = 20, offset = 0) =>
    http
      .get<ClaimSearchResponse>("/claims/search", {
        params: { q, verdict, limit, offset },
      })
      .then((r) => r.data),
};
