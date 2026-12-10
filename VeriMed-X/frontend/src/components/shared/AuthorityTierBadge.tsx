// AuthorityTierBadge — pill that classifies a source by its authority
// score into Tier 1-4.

import { AUTHORITY_TIERS, authorityTier } from "@/constants/colors";

interface Props {
  authorityScore: number;
  compact?: boolean;
}

export function AuthorityTierBadge({ authorityScore, compact = false }: Props) {
  const key = authorityTier(authorityScore);
  const tier = AUTHORITY_TIERS[key];

  return (
    <span className="v-chip">
      <span className="dot" style={{ background: tier.color }} />
      {compact ? key.toUpperCase() : tier.label}
    </span>
  );
}
