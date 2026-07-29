// App.tsx — root routing. Sidebar + AppShell frame the page content.
//
// Routes follow docs/FRONTEND_BRIEF.md §4 exactly:
//   /            → Dashboard
//   /query       → Medical Query (also re-opens /query?session_id=...)
//   /claims      → Claim Explorer
//   /evaluation  → Evaluation Dashboard
//   /history     → Session History
//   /sources     → Source Explorer
//   /system      → System Monitor
//   *            → notFound → navigate to /

import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Sidebar } from "@/components/layout/Sidebar";
import { AppShell } from "@/components/layout/AppShell";
import { DashboardPage } from "@/pages/Dashboard";
import { MedicalQueryPage } from "@/pages/MedicalQuery";
import { ClaimExplorerPage } from "@/pages/ClaimExplorer";
import { EvaluationPage } from "@/pages/Evaluation";
import { SessionHistoryPage } from "@/pages/SessionHistory";
import { SourceExplorerPage } from "@/pages/SourceExplorer";
import { SystemMonitorPage } from "@/pages/SystemMonitor";

// One QueryClient for the whole app. Defaults are tuned for the
// VeriMed-X backend (DeBERTa pipeline runs take 8-14 s, so default
// staleTime is bumped up to avoid unnecessary refetches).
const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime:            30_000,
      retry:                1,
      refetchOnWindowFocus: false,
    },
  },
});

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <div className="min-h-screen flex">
          <Sidebar />
          <Routes>
            <Route element={<AppShell />}>
              <Route path="/"           element={<DashboardPage />} />
              <Route path="/query"      element={<MedicalQueryPage />} />
              <Route path="/claims"     element={<ClaimExplorerPage />} />
              <Route path="/evaluation" element={<EvaluationPage />} />
              <Route path="/history"    element={<SessionHistoryPage />} />
              <Route path="/sources"    element={<SourceExplorerPage />} />
              <Route path="/system"     element={<SystemMonitorPage />} />
              <Route path="*"           element={<Navigate to="/" replace />} />
            </Route>
          </Routes>
        </div>
      </BrowserRouter>
    </QueryClientProvider>
  );
}
