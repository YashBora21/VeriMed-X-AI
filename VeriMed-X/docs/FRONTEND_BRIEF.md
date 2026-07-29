# VeriMed-X — React Frontend Brief
**For:** Frontend Developer  
**Project:** VeriMed-X — Trustworthy Multi-Agent Medical Literature Verification  
**Backend:** FastAPI (Python) — already built and running  
**Your job:** Build the complete React frontend that connects to it

---

## 1. What This Project Does (Read This First)

VeriMed-X is a medical AI system. A user asks a medical question like:

> *"Can Metformin cause Vitamin B12 deficiency?"*

The backend:
1. Retrieves papers from PubMed, WHO guidelines, ICMR guidelines
2. Generates a draft answer grounded in those papers
3. Breaks the answer into individual **atomic claims**
4. Verifies each claim independently using an NLI (Natural Language Inference) model
5. Returns each claim with a verdict: `SUPPORTED`, `NOT_SUPPORTED`, `CONTRADICTED`, or `INSUFFICIENT_EVIDENCE`

**The frontend's job is to make this look like an enterprise medical AI application, not a student project.**

---

## 2. Tech Stack (Recommended)

```
React 18 + TypeScript
React Router v6          (routing between modules)
Tailwind CSS             (styling)
shadcn/ui                (component library — built on Radix UI)
Axios                    (API calls)
Recharts                 (charts for evaluation dashboard)
Lucide React             (icons)
React Query (TanStack)   (server state, caching, loading states)
```

Install commands:
```bash
npx create-react-app verimedx-frontend --template typescript
# or
npm create vite@latest verimedx-frontend -- --template react-ts

npm install axios @tanstack/react-query recharts lucide-react
npx shadcn-ui@latest init
```

---

## 3. App Structure

```
src/
├── api/
│   └── client.ts          ← all API calls in one place
├── components/
│   ├── ui/                ← shadcn components (auto-generated)
│   ├── layout/
│   │   ├── Sidebar.tsx
│   │   ├── Header.tsx
│   │   └── AppShell.tsx
│   └── shared/
│       ├── VerdictBadge.tsx
│       ├── ConfidenceBar.tsx
│       ├── SourceChip.tsx
│       ├── AuthorityTierBadge.tsx
│       └── ClaimCard.tsx
├── pages/
│   ├── Dashboard.tsx       ← landing page with module cards
│   ├── MedicalQuery.tsx    ← Module 1
│   ├── ClaimExplorer.tsx   ← Module 2
│   ├── EvalDashboard.tsx   ← Module 3
│   ├── SessionHistory.tsx  ← Module 4
│   ├── SourceExplorer.tsx  ← Module 5
│   └── SystemMonitor.tsx   ← Module 6
├── types/
│   └── api.ts             ← TypeScript types matching backend schemas
├── hooks/
│   ├── useQuery.ts
│   ├── useMetrics.ts
│   └── useHealth.ts
└── App.tsx
```

---

## 4. Routing

```tsx
// App.tsx
<BrowserRouter>
  <Routes>
    <Route path="/" element={<Dashboard />} />
    <Route path="/query" element={<MedicalQuery />} />
    <Route path="/claims" element={<ClaimExplorer />} />
    <Route path="/evaluation" element={<EvalDashboard />} />
    <Route path="/history" element={<SessionHistory />} />
    <Route path="/sources" element={<SourceExplorer />} />
    <Route path="/system" element={<SystemMonitor />} />
  </Routes>
</BrowserRouter>
```

---

## 5. Design System

### Color Palette

```ts
// src/constants/colors.ts

export const VERDICT_COLORS = {
  SUPPORTED: {
    badge:  "#16a34a",   // green-700
    bg:     "#f0fdf4",   // green-50
    border: "#86efac",   // green-300
    text:   "#14532d",   // green-900
    icon:   "✅",
    label:  "SUPPORTED",
  },
  NOT_SUPPORTED: {
    badge:  "#c2410c",   // orange-700
    bg:     "#fff7ed",
    border: "#fdba74",
    text:   "#7c2d12",
    icon:   "⚠️",
    label:  "NOT SUPPORTED",
  },
  CONTRADICTED: {
    badge:  "#dc2626",   // red-600
    bg:     "#fef2f2",
    border: "#fca5a5",
    text:   "#7f1d1d",
    icon:   "❌",
    label:  "CONTRADICTED",
  },
  INSUFFICIENT_EVIDENCE: {
    badge:  "#475569",   // slate-600
    bg:     "#f8fafc",
    border: "#cbd5e1",
    text:   "#1e293b",
    icon:   "❓",
    label:  "INSUFFICIENT",
  },
} as const;

export const CONFIDENCE_COLOR = (score: number) => {
  if (score >= 0.80) return "#16a34a";   // strong — green
  if (score >= 0.60) return "#d97706";   // moderate — amber
  return "#dc2626";                       // weak — red
};

export const AUTHORITY_TIERS = {
  tier1: { label: "Tier 1 · Primary Evidence",         min: 0.88, color: "#1d4ed8" },
  tier2: { label: "Tier 2 · Global Guideline",         min: 0.75, color: "#7c3aed" },
  tier3: { label: "Tier 3 · India-Specific Guideline", min: 0.60, color: "#0f766e" },
  tier4: { label: "Tier 4 · Review / Secondary",       min: 0.00, color: "#6b7280" },
};

export const APP_COLORS = {
  primary:    "#1e3a5f",   // dark navy — header gradient start
  secondary:  "#2563eb",   // blue-600 — header gradient end, CTA buttons
  surface:    "#ffffff",
  background: "#f8fafc",
  border:     "#e2e8f0",
  text:       "#1e293b",
  muted:      "#64748b",
};
```

### Typography
Use **Inter** font (Google Fonts). Import in `index.html`:
```html
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
```

### Key Design Rules
- Cards: `bg-white border border-slate-200 rounded-xl shadow-sm`
- Page background: `bg-slate-50`
- All confidence/verdict information must be immediately visible — no hiding in tooltips
- Mobile responsive is nice-to-have; desktop-first is acceptable for a viva demo

---

## 6. TypeScript Types

```ts
// src/types/api.ts

export type Verdict =
  | "SUPPORTED"
  | "NOT_SUPPORTED"
  | "CONTRADICTED"
  | "INSUFFICIENT_EVIDENCE";

export type EvidenceStrength = "Strong" | "Moderate" | "Weak";

export interface EvidenceSource {
  source_name:     string;
  source_type:     string;
  authority_score: number;
  pmid?:           string;
  url?:            string;
  title?:          string;
  year?:           number;
}

export interface ClaimVerdictResponse {
  claim_id:               string;
  claim_text:             string;
  verdict:                Verdict;
  confidence:             number;
  evidence_strength:      EvidenceStrength;
  reasoning:              string;
  supporting_evidence:    EvidenceSource[];
  contradicting_evidence: EvidenceSource[];
}

export interface ConflictResolution {
  has_conflict:        boolean;
  supporting_count:    number;
  contradicting_count: number;
  evidence_strength:   string;
  final_verdict:       string;
}

export interface GroundingReport {
  grounding_score:        number;
  valid_citations:        string[];
  hallucinated_citations: string[];
  ungrounded_sentences:   string[];
}

export interface QueryResponse {
  query_id:            string;
  query:               string;
  draft_answer:        string;
  claims:              ClaimVerdictResponse[];
  conflict_resolution: ConflictResolution | null;
  overall_confidence:  number;
  reflection_count:    number;
  processing_time_ms:  number;
  grounding_report:    GroundingReport | null;
}

export interface HealthResponse {
  status:             "ok" | "degraded" | "error";
  version:            string;
  pipeline_loaded:    boolean;
  database_connected: boolean;
}

export interface MetricsResponse {
  total_claims:   number;
  total_sessions: number;
  verdict_distribution: Array<{ verdict: string; count: number; pct: number }>;
  safety_miss: {
    total_priority_claims: number;
    safety_misses:         number;
    miss_rate_pct:         number | null;
  };
  confidence_by_verdict: Array<{
    verdict:         string;
    mean_confidence: number;
    min_confidence:  number;
    max_confidence:  number;
    n:               number;
  }>;
  top_sources: Array<{
    source_name:     string;
    retrieval_count: number;
    mean_authority:  number;
  }>;
}
```

---

## 7. API Client

```ts
// src/api/client.ts

import axios from "axios";
import type { QueryResponse, HealthResponse, MetricsResponse } from "../types/api";

const BASE = import.meta.env.VITE_API_URL ?? "http://localhost:8000/api/v1";

const http = axios.create({ baseURL: BASE, timeout: 90_000 });

// ── Core endpoints (all built in backend) ──────────────────────

export const api = {
  // Run the full verification pipeline
  runQuery: (query: string, sessionId?: string) =>
    http.post<QueryResponse>("/query", { query, session_id: sessionId })
        .then(r => r.data),

  // Retrieve a stored session by ID
  getSession: (sessionId: string) =>
    http.get<QueryResponse>(`/query/${sessionId}`).then(r => r.data),

  // Evaluation dashboard stats
  getMetrics: () =>
    http.get<MetricsResponse>("/metrics").then(r => r.data),

  // Health check
  getHealth: () =>
    http.get<HealthResponse>("/health").then(r => r.data),

  // ── Endpoints your backend teammate needs to add ────────────
  // These are NOT built yet. Tell your backend partner to add them.
  // They all have data in the DB — just need routes + queries.

  // List recent sessions for Session History page
  listSessions: (limit = 20, offset = 0) =>
    http.get("/sessions", { params: { limit, offset } }).then(r => r.data),

  // Search claim ledger for Claim Explorer page
  searchClaims: (q: string, verdict?: string) =>
    http.get("/claims/search", { params: { q, verdict } }).then(r => r.data),

  // Source breakdown for Source Explorer page
  getSources: () =>
    http.get("/sources").then(r => r.data),
};
```

---

## 8. Shared Components

### VerdictBadge.tsx
```tsx
import { VERDICT_COLORS } from "../constants/colors";
import type { Verdict } from "../types/api";

interface Props { verdict: Verdict; size?: "sm" | "md" }

export function VerdictBadge({ verdict, size = "md" }: Props) {
  const cfg = VERDICT_COLORS[verdict];
  return (
    <span style={{ background: cfg.badge, color: "white" }}
      className={`inline-flex items-center gap-1 rounded-full font-semibold
        ${size === "sm" ? "px-2 py-0.5 text-xs" : "px-3 py-1 text-sm"}`}>
      {cfg.icon} {cfg.label}
    </span>
  );
}
```

### ConfidenceBar.tsx
```tsx
import { CONFIDENCE_COLOR } from "../constants/colors";

interface Props { score: number; showLabel?: boolean }

export function ConfidenceBar({ score, showLabel = true }: Props) {
  const color = CONFIDENCE_COLOR(score);
  const pct   = Math.round(score * 100);
  return (
    <div className="w-full">
      {showLabel && (
        <div className="flex justify-between text-xs mb-1">
          <span style={{ color }} className="font-semibold">{pct}% confidence</span>
        </div>
      )}
      <div className="h-1.5 bg-slate-200 rounded-full overflow-hidden">
        <div style={{ width: `${pct}%`, background: color }}
             className="h-full rounded-full transition-all duration-500" />
      </div>
    </div>
  );
}
```

### SourceChip.tsx
```tsx
import type { EvidenceSource } from "../types/api";

interface Props { source: EvidenceSource; role: "supporting" | "contradicting" }

export function SourceChip({ source, role }: Props) {
  const color = role === "supporting" ? "#16a34a" : "#dc2626";
  const href  = source.pmid
    ? `https://pubmed.ncbi.nlm.nih.gov/${source.pmid}`
    : source.url;

  return (
    <span className="inline-flex items-center gap-1.5 bg-slate-100 border
                     border-slate-200 rounded-lg px-2.5 py-1 text-xs text-slate-600 m-0.5">
      <span style={{ color }} className="font-bold">{role === "supporting" ? "↑" : "↓"}</span>
      <span className="font-medium">{source.source_name}</span>
      {source.year && <span className="text-slate-400">({source.year})</span>}
      <span className="text-slate-400">·</span>
      <span className="text-slate-500">{(source.authority_score * 100).toFixed(0)}% authority</span>
      {href && (
        <a href={href} target="_blank" rel="noreferrer"
           className="text-blue-600 hover:underline ml-0.5">↗</a>
      )}
    </span>
  );
}
```

### ClaimCard.tsx
```tsx
import { useState } from "react";
import { ChevronDown, ChevronUp } from "lucide-react";
import type { ClaimVerdictResponse } from "../types/api";
import { VERDICT_COLORS } from "../constants/colors";
import { VerdictBadge } from "./VerdictBadge";
import { ConfidenceBar } from "./ConfidenceBar";
import { SourceChip } from "./SourceChip";

interface Props { claim: ClaimVerdictResponse; index: number }

export function ClaimCard({ claim, index }: Props) {
  const [open, setOpen] = useState(false);
  const cfg = VERDICT_COLORS[claim.verdict];

  return (
    <div className="bg-white border border-slate-200 rounded-xl overflow-hidden
                    shadow-sm mb-3 transition-shadow hover:shadow-md"
         style={{ borderLeft: `4px solid ${cfg.badge}` }}>

      {/* Header */}
      <div className="px-5 pt-4 pb-3">
        <div className="flex items-start justify-between gap-3">
          <div className="flex items-center gap-2 flex-wrap">
            <span className="text-xs font-bold text-slate-400 shrink-0">
              {claim.claim_id}
            </span>
            <VerdictBadge verdict={claim.verdict} size="sm" />
            <span className="text-xs text-slate-400">
              {claim.evidence_strength === "Strong" ? "🟢" :
               claim.evidence_strength === "Moderate" ? "🟡" : "🔴"}
              {" "}{claim.evidence_strength} evidence
            </span>
          </div>
          <button onClick={() => setOpen(!open)}
                  className="text-slate-400 hover:text-slate-600 shrink-0">
            {open ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
          </button>
        </div>

        {/* Claim text */}
        <p className="mt-2.5 text-sm text-slate-700 leading-relaxed">
          {claim.claim_text}
        </p>

        {/* Confidence bar */}
        <div className="mt-3">
          <ConfidenceBar score={claim.confidence} />
        </div>
      </div>

      {/* Expandable: reasoning + sources */}
      {open && (
        <div className="border-t border-slate-100 bg-slate-50 px-5 py-4">
          <p className="text-sm text-slate-600 mb-3">
            <span className="font-semibold">Reasoning: </span>
            {claim.reasoning}
          </p>

          {claim.supporting_evidence.length > 0 && (
            <div className="mb-2">
              <p className="text-xs font-semibold text-slate-500 mb-1.5">
                Supporting sources ({claim.supporting_evidence.length})
              </p>
              <div className="flex flex-wrap gap-1">
                {claim.supporting_evidence.map((s, i) => (
                  <SourceChip key={i} source={s} role="supporting" />
                ))}
              </div>
            </div>
          )}

          {claim.contradicting_evidence.length > 0 && (
            <div>
              <p className="text-xs font-semibold text-slate-500 mb-1.5">
                Contradicting sources ({claim.contradicting_evidence.length})
              </p>
              <div className="flex flex-wrap gap-1">
                {claim.contradicting_evidence.map((s, i) => (
                  <SourceChip key={i} source={s} role="contradicting" />
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
```

---

## 9. Module Specs

---

### MODULE 1 — Medical Query (`/query`)

**Purpose:** The core feature. User submits a medical question, gets a verified answer.

**Layout:**
```
┌──────────────────────────────────────────────────────┐
│  [Text area: "Ask a medical question..."]            │
│  [Verify button]    [Sample questions dropdown]      │
├──────────────────────────────────────────────────────┤
│  Stats row (4 cards):                                │
│  [87% Confidence] [5 Claims] [1 Reflection] [No Conflict] │
├──────────────────────────────────────────────────────┤
│  ⚠️ CONFLICT BANNER (if has_conflict=true)          │
├──────────────────────────────────────────────────────┤
│  Verdict summary bar: ✅3  ❌1  ❓1                  │
├──────────────────────────────────────────────────────┤
│  [ClaimCard x5]                                      │
├──────────────────────────────────────────────────────┤
│  [Draft Answer] (collapsed accordion)                │
│  [Grounding Report] (collapsed accordion)            │
└──────────────────────────────────────────────────────┘
```

**States to handle:**
- Idle (empty state with example query suggestions)
- Loading (show a step-by-step progress indicator, ~10 s wait)
- Success (show results)
- Error (network down, timeout, API error — each with a specific message)

**Loading state — show these steps sequentially:**
```
Step 1: 🔍 Research Agent retrieving evidence from PubMed, WHO, ICMR...
Step 2: ✍️  Synthesizer Agent generating grounded draft answer...
Step 3: ⚗️  Claim Extractor decomposing answer into atomic claims...
Step 4: 🧬 Verification Agent running NLI entailment checks...
Step 5: 🔎 Evidence Conflict Resolver analysing disagreements...
```
Use a 2.5 s interval per step with an animated progress bar.

**Conflict banner (show only when `conflict_resolution.has_conflict === true`):**
```tsx
<div className="bg-amber-50 border border-amber-300 border-l-4 border-l-amber-500
                rounded-lg p-4 mb-4">
  <p className="font-semibold text-amber-800">⚠️ Evidence Conflict Detected</p>
  <p className="text-sm text-amber-700 mt-1">
    {conflict.supporting_count} claim(s) supported · {conflict.contradicting_count} contradicted
  </p>
  <p className="text-sm font-semibold text-amber-900 mt-1">{conflict.final_verdict}</p>
</div>
```

**API call:**
```ts
POST /api/v1/query
Body: { query: string }
Response: QueryResponse
```

---

### MODULE 2 — Claim Explorer (`/claims`)

**Purpose:** Browse and search the claim ledger — all previously verified claims across all sessions. Teachers love searchable data. Makes the project look like a real system with history.

**Layout:**
```
┌──────────────────────────────────────────────────────┐
│  [Search box: "Search claims..."]  [Verdict filter ▼]│
├──────────────────────────────────────────────────────┤
│  Results count: "47 claims found for 'metformin'"    │
├──────────────────────────────────────────────────────┤
│  Claim row (table-style):                            │
│  [C001] [SUPPORTED ✅] Metformin reduces B12 levels  │
│         Confidence: 91% · PubMed · 2 sources         │
│  [C002] [CONTRADICTED ❌] All patients develop...    │
│  ...                                                 │
└──────────────────────────────────────────────────────┘
```

**Filters:**
- Text search (searches claim_text)
- Verdict filter dropdown (All / SUPPORTED / NOT_SUPPORTED / CONTRADICTED / INSUFFICIENT)
- Sort: confidence desc / date desc

**Claim row component:**
Each row is compact (not a full card). On click, expand inline to show reasoning + sources.

**⚠️ Backend note:** Needs new endpoint. Tell your backend teammate:
```
GET /api/v1/claims/search?q=metformin&verdict=SUPPORTED&limit=20&offset=0
Response: { total: number, claims: ClaimVerdictResponse[] }
```

---

### MODULE 3 — Evaluation Dashboard (`/evaluation`)

**Purpose:** Show system performance metrics. This is your research contribution made visual.

**Layout:**
```
┌──────────────────────────────────────────────────────┐
│  4 KPI cards:                                        │
│  [Total Claims] [Total Sessions] [Safety Miss %] [Mean Confidence] │
├─────────────────────────┬────────────────────────────┤
│  Verdict Distribution   │  Confidence by Verdict      │
│  (Donut chart)          │  (Bar chart)               │
│  ✅ 60%  ❌ 15%         │  SUPPORTED:   0.87         │
│  ⚠️ 10%  ❓ 15%         │  CONTRADICTED: 0.72        │
├─────────────────────────┴────────────────────────────┤
│  Top Retrieved Sources (horizontal bar chart)         │
│  PubMed     ████████████████  142 retrievals (0.88 auth) │
│  WHO        ██████            38  retrievals (0.90 auth) │
│  ICMR       ████              22  retrievals (0.87 auth) │
├──────────────────────────────────────────────────────┤
│  Safety Miss Rate panel:                             │
│  "X of Y priority claims had no supporting evidence" │
│  Priority = dosage / contraindication / interaction  │
└──────────────────────────────────────────────────────┘
```

**Charts:** Use Recharts.
- Donut: `PieChart` with `innerRadius` for verdict distribution
- Bar: `BarChart` for confidence by verdict and source frequency

**API call:**
```
GET /api/v1/metrics
Response: MetricsResponse
```

---

### MODULE 4 — Session History (`/history`)

**Purpose:** Show all previous queries. User can click to re-open any past result.

**Layout:**
```
┌──────────────────────────────────────────────────────┐
│  Recent Sessions                    [Search sessions] │
├──────────────────────────────────────────────────────┤
│  Session row:                                        │
│  🔬 "Can Metformin cause B12 deficiency?"            │
│     5 claims · 87% confidence · No conflict          │
│     2 min ago · Session: abc-123  [Open ↗]           │
│  ─────────────────────────────────────────────────   │
│  🔬 "Is Aspirin safe in dengue?"                     │
│     3 claims · 72% confidence · Conflict detected    │
│     1 hour ago · Session: def-456  [Open ↗]          │
└──────────────────────────────────────────────────────┘
```

**"Open" button** navigates to `/query?session_id=abc-123` and loads that session's results from the API.

**⚠️ Backend note:** Needs new endpoint:
```
GET /api/v1/sessions?limit=20&offset=0
Response: {
  total: number,
  sessions: Array<{
    session_id: string,
    query: string,
    overall_confidence: number,
    has_conflict: boolean,
    claim_count: number,
    reflection_count: number,
    processing_time_ms: number,
    created_at: string
  }>
}
```

---

### MODULE 5 — Source Explorer (`/sources`)

**Purpose:** Show which knowledge sources the system uses and how authoritative they are.

**Layout:**
```
┌──────────────────────────────────────────────────────┐
│  Knowledge Sources in VeriMed-X Corpus               │
├──────────────────────────────────────────────────────┤
│  Source card grid (2 columns):                       │
│                                                      │
│  ┌─────────────────────┐  ┌─────────────────────┐   │
│  │ 📄 PubMed           │  │ 🏥 WHO               │   │
│  │ Tier 1 · 0.88 auth  │  │ Tier 2 · 0.90 auth  │   │
│  │ 142 retrievals      │  │ 38 retrievals        │   │
│  │ Research papers,    │  │ Global clinical      │   │
│  │ clinical trials,    │  │ guidelines and       │   │
│  │ systematic reviews  │  │ disease reports      │   │
│  └─────────────────────┘  └─────────────────────┘   │
│                                                      │
│  ┌─────────────────────┐  ┌─────────────────────┐   │
│  │ 🇮🇳 ICMR            │  │ 📚 Review Articles   │   │
│  │ Tier 3 · 0.87 auth  │  │ Tier 4 · 0.65 auth  │   │
│  │ India-specific      │  │ Secondary synthesis  │   │
│  │ 22 retrievals       │  │ 18 retrievals        │   │
│  └─────────────────────┘  └─────────────────────┘   │
├──────────────────────────────────────────────────────┤
│  Authority Tier Explanation:                         │
│  Tier 1: Peer-reviewed papers (RCTs, systematic reviews) │
│  Tier 2: Global guidelines (WHO)                     │
│  Tier 3: India-specific guidelines (ICMR, AIIMS)     │
│  Tier 4: Review articles, secondary literature       │
└──────────────────────────────────────────────────────┘
```

**Static content** for the tier explanation is fine — this is educational. The retrieval frequency numbers come from the API.

**⚠️ Backend note:** Can be derived from the metrics endpoint's `top_sources` field — no new endpoint needed.

---

### MODULE 6 — System Monitor (`/system`)

**Purpose:** Live system health during demo. Prevents embarrassing "is the API running?" moments during viva.

**Layout:**
```
┌──────────────────────────────────────────────────────┐
│  System Health                              🟢 All OK │
├─────────────────────────┬────────────────────────────┤
│  Service Status         │  Version Info               │
│                         │                            │
│  🟢 Pipeline            │  VeriMed-X v1.0.0          │
│  🟢 DeBERTa NLI Model   │  LangGraph 0.1.19          │
│  🟢 FAISS Vector Store  │  DeBERTa-v3-base-mnli      │
│  🟢 PostgreSQL          │  all-MiniLM-L6-v2          │
│  🟢 Groq LLM API        │                            │
├─────────────────────────┴────────────────────────────┤
│  Recent Latency (last 5 sessions):                   │
│  Session 1: 8,240 ms  ████████                       │
│  Session 2: 11,320 ms ███████████                    │
│  Session 3: 9,870 ms  █████████                      │
│  Average: 9,810 ms                                   │
└──────────────────────────────────────────────────────┘
```

**Auto-refresh** every 30 seconds using React Query's `refetchInterval`.

**API call:**
```
GET /api/v1/health
Response: { status, version, pipeline_loaded, database_connected }
```

For latency data, pull from:
```
GET /api/v1/sessions?limit=5
```
And display `processing_time_ms` from each session.

---

### DASHBOARD HOME (`/`)

**Purpose:** Landing page. Links to all 6 modules. Should look like an enterprise dashboard.

**Layout:**
```
┌──────────────────────────────────────────────────────┐
│  VeriMed-X                              🟢 System OK │
│  Trustworthy Medical Literature Verification         │
├──────────────────────────────────────────────────────┤
│  Quick stats row:  [42 Claims] [8 Sessions] [89% Avg Confidence] │
├──────────────────────────────────────────────────────┤
│  Module cards (2×3 grid):                            │
│                                                      │
│  ┌──────────────┐  ┌──────────────┐  ┌────────────┐ │
│  │ 🔬 Medical   │  │ 🔎 Claim     │  │ 📊 Eval    │ │
│  │    Query     │  │    Explorer  │  │    Dashboard│ │
│  │              │  │              │  │            │ │
│  │ Ask and      │  │ Search all   │  │ Faithfulness│ │
│  │ verify any   │  │ verified     │  │ safety miss │ │
│  │ medical      │  │ claims       │  │ latency     │ │
│  │ question     │  │ across all   │  │ metrics     │ │
│  │              │  │ sessions     │  │            │ │
│  │ [Open →]     │  │ [Open →]     │  │ [Open →]   │ │
│  └──────────────┘  └──────────────┘  └────────────┘ │
│                                                      │
│  ┌──────────────┐  ┌──────────────┐  ┌────────────┐ │
│  │ 🕐 Session   │  │ 📚 Source    │  │ ⚙️ System  │ │
│  │    History   │  │    Explorer  │  │    Monitor │ │
│  │ [Open →]     │  │ [Open →]     │  │ [Open →]   │ │
│  └──────────────┘  └──────────────┘  └────────────┘ │
└──────────────────────────────────────────────────────┘
```

---

## 10. Sidebar / Navigation

Always visible on the left side (collapsible on mobile).

```
┌──────────────────┐
│  🔬 VeriMed-X    │
│  v1.0.0          │
├──────────────────┤
│  🏠 Dashboard    │
│  🔬 Medical Query│
│  🔎 Claim Explorer│
│  📊 Evaluation   │
│  🕐 History      │
│  📚 Sources      │
│  ⚙️  System      │
├──────────────────┤
│  🟢 System: OK   │
│  42 claims · 8 sessions │
└──────────────────┘
```

Status dot in sidebar updates from `/api/v1/health` every 30 s.

---

## 11. Environment Variables

Create a `.env` file in the React project root:

```
VITE_API_URL=http://localhost:8000/api/v1
```

For production (Docker), this will be:
```
VITE_API_URL=http://backend:8000/api/v1
```

---

## 12. Backend Endpoints — What's Built vs What's Needed

| Endpoint | Status | Used By |
|---|---|---|
| `POST /api/v1/query` | ✅ Built | Medical Query |
| `GET /api/v1/query/{id}` | ✅ Built | Session History (open) |
| `GET /api/v1/metrics` | ✅ Built | Evaluation Dashboard, Source Explorer |
| `GET /api/v1/health` | ✅ Built | System Monitor, Sidebar |
| `GET /api/v1/sessions` | ❌ Needs adding | Session History |
| `GET /api/v1/claims/search` | ❌ Needs adding | Claim Explorer |

Tell your backend teammate to add the two missing endpoints. Both are simple DB queries — the data is already in the `query_sessions` and `claim_ledger` tables.

---

## 13. What "Done" Looks Like

The frontend is complete when:
- [ ] All 6 module pages render without errors
- [ ] `POST /query` works end-to-end and shows claim cards
- [ ] Verdict badges show correct colors
- [ ] Confidence bars animate on load
- [ ] Conflict banner appears when `has_conflict=true`
- [ ] Evaluation dashboard shows charts from `/metrics`
- [ ] System monitor shows green/red status from `/health`
- [ ] Sidebar navigation links to all pages
- [ ] Loading states show the 5-step progress indicator on the query page
- [ ] Error states handle network failure gracefully

---

## 14. Sample Response (for UI testing without backend)

Use this mock data to build the UI before the backend is connected:

```json
{
  "query_id": "abc-123",
  "query": "Can Metformin cause Vitamin B12 deficiency?",
  "draft_answer": "Metformin has been associated with reduced serum vitamin B12 levels in patients with type 2 diabetes. [CHUNK_001] The mechanism involves interference with calcium-dependent absorption of the intrinsic factor-B12 complex. [CHUNK_004] According to ICMR guidelines, annual B12 monitoring is recommended for long-term metformin users. [CHUNK_009]",
  "claims": [
    {
      "claim_id": "C001",
      "claim_text": "Metformin may reduce serum vitamin B12 levels in patients with type 2 diabetes.",
      "verdict": "SUPPORTED",
      "confidence": 0.91,
      "evidence_strength": "Strong",
      "reasoning": "Supported by 3 PubMed sources including a 2019 systematic review (PMID 29704894). Confidence 91%, Strong evidence.",
      "supporting_evidence": [
        { "source_name": "PubMed", "source_type": "paper", "authority_score": 0.95, "pmid": "29704894", "year": 2019, "title": "Prevalence of B12 deficiency in metformin-treated T2DM" }
      ],
      "contradicting_evidence": []
    },
    {
      "claim_id": "C002",
      "claim_text": "All patients taking Metformin develop vitamin B12 deficiency.",
      "verdict": "CONTRADICTED",
      "confidence": 0.82,
      "evidence_strength": "Moderate",
      "reasoning": "Contradicted by 2 cohort studies showing only 10-30% prevalence, not universal deficiency.",
      "supporting_evidence": [],
      "contradicting_evidence": [
        { "source_name": "PubMed", "source_type": "paper", "authority_score": 0.85, "pmid": "19190207", "year": 2010, "title": "B12 deficiency prevalence in metformin users" }
      ]
    },
    {
      "claim_id": "C003",
      "claim_text": "Annual serum vitamin B12 monitoring is recommended for patients on long-term metformin therapy.",
      "verdict": "SUPPORTED",
      "confidence": 0.94,
      "evidence_strength": "Strong",
      "reasoning": "Directly supported by ICMR clinical practice guidelines (2023).",
      "supporting_evidence": [
        { "source_name": "ICMR", "source_type": "guideline", "authority_score": 0.87, "url": "https://www.icmr.gov.in/", "year": 2023, "title": "ICMR CPG for Type 2 Diabetes Management" }
      ],
      "contradicting_evidence": []
    }
  ],
  "conflict_resolution": {
    "has_conflict": true,
    "supporting_count": 2,
    "contradicting_count": 1,
    "evidence_strength": "Moderate",
    "final_verdict": "EVIDENCE SUPPORTS WITH NOTABLE DISSENT — 2 claims supported, 1 contradicted."
  },
  "overall_confidence": 0.87,
  "reflection_count": 0,
  "processing_time_ms": 9240,
  "grounding_report": {
    "grounding_score": 0.95,
    "valid_citations": ["[CHUNK_001]", "[CHUNK_004]", "[CHUNK_009]"],
    "hallucinated_citations": [],
    "ungrounded_sentences": []
  }
}
```

Save this as `src/mocks/queryResponse.json` and use it while building the UI.

---

*Built by: [Your Name] (backend) | [Teammate Name] (frontend)*  
*Project: VeriMed-X — BE Final Year Project 2024–25*
