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
    badge:  "#16a34a",   // green-600
    bg:     "#f0fdf4",   // green-50
    border: "#86efac",   // green-300
    text:   "#14532d",   // green-900
    icon:   "✅",
    label:  "SUPPORTED",
  },
  NOT_SUPPORTED: {
    badge:  "#c2410c",   // orange-700
    bg:     "#fff7ed",   // orange-50
    border: "#fdba74",   // orange-300
    text:   "#7c2d12",   // orange-900
    icon:   "⚠️",
    label:  "NOT SUPPORTED",
  },
  CONTRADICTED: {
    badge:  "#dc2626",   // red-600
    bg:     "#fef2f2",   // red-50
    border: "#fca5a5",   // red-300
    text:   "#7f1d1d",   // red-900
    icon:   "❌",
    label:  "CONTRADICTED",
  },
  EVIDENCE_INCONCLUSIVE: {
    badge:  "#7c3aed",   // violet-600
    bg:     "#f5f3ff",   // violet-50
    border: "#c4b5fd",   // violet-300
    text:   "#4c1d95",   // violet-900
    icon:   "⚖️",
    label:  "INCONCLUSIVE",
  },
  INSUFFICIENT_EVIDENCE: {
    badge:  "#475569",   // slate-600
    bg:     "#f8fafc",   // slate-50
    border: "#cbd5e1",   // slate-300
    text:   "#1e293b",   // slate-800
    icon:   "❓",
    label:  "INSUFFICIENT",
  },
};

export function confidenceColor(score: number): string {
  if (score >= 0.80) return "#16a34a";   // strong — green
  if (score >= 0.60) return "#d97706";   // moderate — amber
  return "#dc2626";                       // weak — red
}

export type AuthorityTierKey = "tier1" | "tier2" | "tier3" | "tier4";

export const AUTHORITY_TIERS: Record<
  AuthorityTierKey,
  { label: string; min: number; color: string; description: string; emoji: string }
> = {
  tier1: {
    label: "Tier 1 · Primary Evidence",
    min: 0.88,
    color: "#1d4ed8", // blue-700
    description: "Peer-reviewed research papers, RCTs, systematic reviews",
    emoji: "📄",
  },
  tier2: {
    label: "Tier 2 · Global Guideline",
    min: 0.75,
    color: "#7c3aed", // violet-600
    description: "Global clinical guidelines and disease reports (e.g. WHO)",
    emoji: "🏥",
  },
  tier3: {
    label: "Tier 3 · India-Specific Guideline",
    min: 0.60,
    color: "#0f766e", // teal-700
    description: "India-specific guidelines (ICMR, AIIMS, national bodies)",
    emoji: "🇮🇳",
  },
  tier4: {
    label: "Tier 4 · Review / Secondary",
    min: 0.0,
    color: "#6b7280", // gray-500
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
  primary:    "#1e3a5f",
  secondary:  "#2563eb",
  surface:    "#ffffff",
  background: "#f8fafc",
  border:     "#e2e8f0",
  text:       "#1e293b",
  muted:      "#64748b",
};
