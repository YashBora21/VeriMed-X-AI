// App.tsx — root routing. Header + AppShell frame the page content.

import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { ThemeProvider } from "@/components/theme/ThemeProvider";
import { Sidebar } from "@/components/layout/Sidebar";
import { AppShell } from "@/components/layout/AppShell";
import { DashboardPage } from "@/pages/Dashboard";
import { MedicalQueryPage } from "@/pages/MedicalQuery";
import { ClaimExplorerPage } from "@/pages/ClaimExplorer";
import { EvaluationPage } from "@/pages/Evaluation";
import { SessionHistoryPage } from "@/pages/SessionHistory";
import { SourceExplorerPage } from "@/pages/SourceExplorer";
import { SystemMonitorPage } from "@/pages/SystemMonitor";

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
      <ThemeProvider>
        <BrowserRouter>
          <div
            className="min-h-screen flex flex-col relative"
            style={{ background: "var(--bg)", color: "var(--text)" }}
          >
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
      </ThemeProvider>
    </QueryClientProvider>
  );
}
