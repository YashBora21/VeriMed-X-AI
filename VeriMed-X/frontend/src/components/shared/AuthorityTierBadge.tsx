// AuthorityTierBadge — small badge that classifies a source by its
// authority score into Tier 1-4 (peer-reviewed → secondary).

import { AUTHORITY_TIERS, authorityTier } from "@/constants/colors";

interface Props {
  authorityScore: number;
  compact?: boolean;
}

export function AuthorityTierBadge({ authorityScore, compact = false }: Props) {
  const key = authorityTier(authorityScore);
  const tier = AUTHORITY_TIERS[key];

  if (compact) {
    return (
      <span
        className="inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-semibold text-white"
        style={{ background: tier.color }}
        title={tier.label}
      >
        {tier.emoji} {key.toUpperCase()}
      </span>
    );
  }

  return (
    <span
      className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-semibold text-white"
      style={{ background: tier.color }}
    >
      <span aria-hidden>{tier.emoji}</span>
      {tier.label}
    </span>
  );
}
