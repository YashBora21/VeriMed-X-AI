// VeriMed-X API contract.
// Mirrors backend/api/schemas.py and backend/db/claim_ledger.py.

export type Verdict =
  | "SUPPORTED"
  | "NOT_SUPPORTED"
  | "CONTRADICTED"
  | "EVIDENCE_INCONCLUSIVE"
  | "INSUFFICIENT_EVIDENCE";

export type EvidenceStrength = "Strong" | "Moderate" | "Weak";

export interface EvidenceSource {
  source_name: string;
  source_type: string;
  authority_score: number;
  pmid?: string | null;
  url?: string | null;
  title?: string | null;
  year?: number | null;
  excerpt?: string | null; // short span of the matched passage
}

export interface ClaimVerdictResponse {
  claim_id: string;
  claim_text: string;
  verdict: Verdict;
  confidence: number;
  nli_score?: number;      // best-chunk DeBERTa entailment
  is_priority?: boolean;   // dosage / contraindication / interaction
  evidence_strength: EvidenceStrength;
  reasoning: string;
  supporting_evidence: EvidenceSource[];
  contradicting_evidence: EvidenceSource[];
}

export interface ConflictResolution {
  has_conflict: boolean;
  supporting_count: number;        // claims supported
  contradicting_count: number;     // claims contradicted
  inconclusive_count?: number;     // claims whose sources disagree
  supporting_sources?: number;     // distinct supporting studies (FR8a)
  contradicting_sources?: number;  // distinct contradicting studies (FR8a)
  evidence_strength: string;
  final_verdict: string;
}

export interface GroundingReport {
  grounding_score: number;
  valid_citations: string[];
  hallucinated_citations: string[];
  ungrounded_sentences: string[];
}

export interface QueryResponse {
  query_id: string;
  query: string;
  draft_answer: string;
  claims: ClaimVerdictResponse[];
  conflict_resolution: ConflictResolution | null;
  overall_confidence: number;
  reflection_count: number;
  processing_time_ms: number;
  grounding_report: GroundingReport | null;
}

export interface HealthResponse {
  status: "ok" | "degraded" | "error";
  version: string;
  pipeline_loaded: boolean;
  database_connected: boolean;
}

export interface VerdictDistributionItem {
  verdict: string;
  count: number;
  pct: number;
}

export interface SafetyMissStat {
  total_priority_claims: number;
  safety_misses: number;
  miss_rate_pct: number | null;
}

export interface ConfidenceByVerdict {
  verdict: string;
  mean_confidence: number;
  min_confidence: number;
  max_confidence: number;
  n: number;
}

export interface SourceStat {
  source_name: string;
  retrieval_count: number;
  mean_authority: number;
}

export interface MetricsResponse {
  total_claims: number;
  total_sessions: number;
  verdict_distribution: VerdictDistributionItem[];
  safety_miss: SafetyMissStat;
  confidence_by_verdict: ConfidenceByVerdict[];
  top_sources: SourceStat[];
}

export interface SessionListItem {
  session_id: string;
  query: string;
  overall_confidence: number;
  has_conflict: boolean;
  claim_count: number;
  reflection_count: number;
  processing_time_ms: number;
  created_at: string;
}

export interface SessionListResponse {
  total: number;
  sessions: SessionListItem[];
}

export interface ClaimSearchItem {
  claim_id: string;
  claim_text: string;
  verdict: Verdict;
  confidence: number;
  evidence_strength: EvidenceStrength;
  reasoning: string;
  supporting_evidence: EvidenceSource[];
  contradicting_evidence: EvidenceSource[];
  is_priority: boolean;
  session_id: string;
  query: string;
  similarity: number | null;
}

export interface ClaimSearchResponse {
  total: number;
  limit: number;
  offset: number;
  query: string;
  claims: ClaimSearchItem[];
}
