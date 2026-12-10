// Verdict colors, confidence colors, and authority tier colors.
// Kept as plain constants (not CSS-in-JS) so they're trivially
// importable from any component, in any context.
//
// Color palette follows the FRONTEND_BRIEF.md spec — slightly tweaked
// for a touch more contrast on slate backgrounds.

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
    badge:  "#22c55e",
    bg:     "#09090B",
    border: "#22c55e",
    text:   "#FAFAFA",
    icon:   "✅",
    label:  "SUPPORTED",
  },
  NOT_SUPPORTED: {
    badge:  "#f97316",
    bg:     "#09090B",
    border: "#f97316",
    text:   "#FAFAFA",
    icon:   "⚠️",
    label:  "NOT SUPPORTED",
  },
  CONTRADICTED: {
    badge:  "#ef4444",
    bg:     "#09090B",
    border: "#ef4444",
    text:   "#FAFAFA",
    icon:   "❌",
    label:  "CONTRADICTED",
  },
  EVIDENCE_INCONCLUSIVE: {
    badge:  "#DFE104",
    bg:     "#09090B",
    border: "#DFE104",
    text:   "#000000",
    icon:   "⚖️",
    label:  "INCONCLUSIVE",
  },
  INSUFFICIENT_EVIDENCE: {
    badge:  "#A1A1AA",
    bg:     "#09090B",
    border: "#3F3F46",
    text:   "#FAFAFA",
    icon:   "❓",
    label:  "INSUFFICIENT",
  },
};

export function confidenceColor(score: number): string {
  if (score >= 0.80) return "#22c55e";
  if (score >= 0.60) return "#DFE104";
  return "#ef4444";
}

export type AuthorityTierKey = "tier1" | "tier2" | "tier3" | "tier4";

export const AUTHORITY_TIERS: Record<
  AuthorityTierKey,
  { label: string; min: number; color: string; description: string; emoji: string }
> = {
  tier1: {
    label: "Tier 1 · Primary Evidence",
    min: 0.88,
    color: "#DFE104",
    description: "Peer-reviewed research papers, RCTs, systematic reviews",
    emoji: "📄",
  },
  tier2: {
    label: "Tier 2 · Global Guideline",
    min: 0.75,
    color: "#FAFAFA",
    description: "Global clinical guidelines and disease reports (e.g. WHO)",
    emoji: "🏥",
  },
  tier3: {
    label: "Tier 3 · India-Specific Guideline",
    min: 0.60,
    color: "#A1A1AA",
    description: "India-specific guidelines (ICMR, AIIMS, national bodies)",
    emoji: "🇮🇳",
  },
  tier4: {
    label: "Tier 4 · Review / Secondary",
    min: 0.0,
    color: "#3F3F46",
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
  primary:    "#09090B",
  secondary:  "#DFE104",
  surface:    "#27272A",
  background: "#09090B",
  border:     "#3F3F46",
  text:       "#FAFAFA",
  muted:      "#A1A1AA",
};
