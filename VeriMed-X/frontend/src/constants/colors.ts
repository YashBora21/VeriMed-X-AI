// Verdict, confidence and authority-tier colours.
// Values are CSS custom properties so the whole palette flips with the
// active theme (dark / light) while staying inside the locked brand hues.

export type VerdictKey =
  | "SUPPORTED"
  | "NOT_SUPPORTED"
  | "CONTRADICTED"
  | "EVIDENCE_INCONCLUSIVE"
  | "INSUFFICIENT_EVIDENCE";

export const VERDICT_COLORS: Record<
  VerdictKey,
  { badge: string; bg: string; border: string; text: string; icon: string; label: string }
> = {
  SUPPORTED: {
    badge:  "var(--success)",
    bg:     "var(--surface)",
    border: "var(--success)",
    text:   "var(--text)",
    icon:   "●",
    label:  "Supported",
  },
  NOT_SUPPORTED: {
    badge:  "var(--warn)",
    bg:     "var(--surface)",
    border: "var(--warn)",
    text:   "var(--text)",
    icon:   "●",
    label:  "Not supported",
  },
  CONTRADICTED: {
    badge:  "var(--danger)",
    bg:     "var(--surface)",
    border: "var(--danger)",
    text:   "var(--text)",
    icon:   "●",
    label:  "Contradicted",
  },
  EVIDENCE_INCONCLUSIVE: {
    badge:  "var(--accent)",
    bg:     "var(--surface)",
    border: "var(--accent)",
    text:   "var(--text)",
    icon:   "●",
    label:  "Inconclusive",
  },
  INSUFFICIENT_EVIDENCE: {
    badge:  "var(--text-muted)",
    bg:     "var(--surface)",
    border: "var(--border)",
    text:   "var(--text)",
    icon:   "●",
    label:  "Insufficient",
  },
};

// Maps a verdict to the v-chip status modifier used across the UI.
export function verdictChipClass(verdict: string): string {
  switch (verdict) {
    case "SUPPORTED":
      return "is-pass";
    case "CONTRADICTED":
      return "is-fail";
    case "EVIDENCE_INCONCLUSIVE":
      return "is-accent";
    default:
      return "is-warn";
  }
}

export function confidenceColor(score: number): string {
  if (score >= 0.80) return "var(--success)";
  if (score >= 0.60) return "var(--accent)";
  return "var(--danger)";
}

export type AuthorityTierKey = "tier1" | "tier2" | "tier3" | "tier4";

export const AUTHORITY_TIERS: Record<
  AuthorityTierKey,
  { label: string; min: number; color: string; description: string; emoji: string }
> = {
  tier1: {
    label: "Tier 1 · Primary Evidence",
    min: 0.88,
    color: "var(--accent)",
    description: "Peer-reviewed research papers, RCTs, systematic reviews",
    emoji: "📄",
  },
  tier2: {
    label: "Tier 2 · Global Guideline",
    min: 0.75,
    color: "var(--success)",
    description: "Global clinical guidelines and disease reports (e.g. WHO)",
    emoji: "🏥",
  },
  tier3: {
    label: "Tier 3 · India-Specific Guideline",
    min: 0.60,
    color: "var(--text-muted)",
    description: "India-specific guidelines (ICMR, AIIMS, national bodies)",
    emoji: "🇮🇳",
  },
  tier4: {
    label: "Tier 4 · Review / Secondary",
    min: 0.0,
    color: "var(--text-faint)",
    description: "Review articles, secondary literature, expert opinion",
    emoji: "📚",
  },
};

export function authorityTier(authorityScore: number): AuthorityTierKey {
  if (authorityScore >= AUTHORITY_TIERS.tier1.min) return "tier1";
  if (authorityScore >= AUTHORITY_TIERS.tier2.min) return "tier2";
  if (authorityScore >= AUTHORITY_TIERS.tier3.min) return "tier3";
  return "tier4";
}

export const APP_COLORS = {
  primary:    "var(--bg)",
  secondary:  "var(--accent)",
  surface:    "var(--surface-2)",
  background: "var(--bg)",
  border:     "var(--border)",
  text:       "var(--text)",
  muted:      "var(--text-muted)",
};
