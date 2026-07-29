// Re-export authority tier helpers under a "roles" namespace so
// pages can import them as a logical group (e.g. import { AUTHORITY_TIERS }
// from "@/constants/roles" alongside authorityTier). The canonical
// implementation lives in colors.ts.

export { AUTHORITY_TIERS, authorityTier } from "./colors";
export type { AuthorityTierKey } from "./colors";
