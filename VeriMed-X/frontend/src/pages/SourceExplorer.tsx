// SourceExplorer — static knowledge-tier cards with live retrieval
// counts pulled from /metrics.top_sources.

import { useMemo } from "react";
import { AUTHORITY_TIERS, type AuthorityTierKey } from "@/constants/roles";
import { useMetrics } from "@/hooks/useApi";
import { pct } from "@/lib/utils";

// We mirror AUTHORITY_TIERS here with descriptions that match the
// brief. The colour/label/tier bands come from the shared constants
// module; only the per-source description is page-local.
const TIER_DESCRIPTIONS: Record<AuthorityTierKey, { name: string; description: string; emoji: string }> = {
  tier1: { name: "PubMed",          description: "Research papers, clinical trials, systematic reviews", emoji: "📄" },
  tier2: { name: "WHO",             description: "Global clinical guidelines and disease reports",       emoji: "🏥" },
  tier3: { name: "ICMR",            description: "India-specific guidelines (Type 2 Diabetes, TB, etc.)", emoji: "🇮🇳" },
  tier4: { name: "Review Articles", description: "Secondary synthesis and expert opinion",               emoji: "📚" },
};

export function SourceExplorerPage() {
  const { data, isLoading, isError, error } = useMetrics();

  const tierCounts = useMemo(() => {
    const counts: Record<AuthorityTierKey, { retrievals: number; meanAuthority: number; n: number }> = {
      tier1: { retrievals: 0, meanAuthority: 0, n: 0 },
      tier2: { retrievals: 0, meanAuthority: 0, n: 0 },
      tier3: { retrievals: 0, meanAuthority: 0, n: 0 },
      tier4: { retrievals: 0, meanAuthority: 0, n: 0 },
    };
    for (const s of data?.top_sources ?? []) {
      // Map by source name to tier
      const tier: AuthorityTierKey =
        s.source_name === "PubMed" ? "tier1" :
        s.source_name === "WHO"    ? "tier2" :
        s.source_name === "ICMR"   ? "tier3" :
        "tier4";
      counts[tier].retrievals += s.retrieval_count;
      counts[tier].meanAuthority += s.mean_authority;
      counts[tier].n += 1;
    }
    // average
    for (const k of Object.keys(counts) as AuthorityTierKey[]) {
      counts[k].meanAuthority = counts[k].n > 0 ? counts[k].meanAuthority / counts[k].n : AUTHORITY_TIERS[k].min;
    }
    return counts;
  }, [data]);

  return (
    <div className="space-y-6">
      <div className="card p-5">
        <h3 className="text-sm font-semibold text-slate-800 mb-3">Knowledge sources in VeriMed-X corpus</h3>
        <p className="text-sm text-slate-600 max-w-3xl">
          VeriMed-X retrieves evidence from four authority tiers. Higher tiers
          carry more weight in the conflict resolver; the brief specifies the
          bands below.
        </p>
      </div>

      {isError && <div className="card p-4 text-sm text-red-700">Failed: {(error as Error).message}</div>}
      {isLoading && <div className="card p-6 text-sm text-slate-500">Loading metrics…</div>}

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
        {(Object.keys(AUTHORITY_TIERS) as AuthorityTierKey[]).map((k) => {
          const tier = AUTHORITY_TIERS[k];
          const desc = TIER_DESCRIPTIONS[k];
          const live = tierCounts[k];
          return (
            <div key={k} className="card p-5">
              <div className="flex items-start gap-3">
                <div
                  className="w-12 h-12 rounded-xl flex items-center justify-center text-white text-xl shrink-0"
                  style={{ background: tier.color }}
                  aria-hidden
                >
                  {desc.emoji}
                </div>
                <div className="flex-1 min-w-0">
                  <p className="text-base font-semibold text-slate-900">{desc.name}</p>
                  <p className="text-xs text-slate-500 mt-0.5">{tier.label}</p>
                  <p className="text-sm text-slate-600 mt-2">{desc.description}</p>
                  <div className="mt-3 flex items-center gap-3 text-xs text-slate-500">
                    <span>
                      <span className="font-semibold text-slate-700">{live.retrievals.toLocaleString()}</span> retrievals
                    </span>
                    <span>·</span>
                    <span>
                      <span className="font-semibold text-slate-700">{pct(live.meanAuthority || tier.min, 2)}</span> mean authority
                    </span>
                  </div>
                </div>
              </div>
            </div>
          );
        })}
      </div>

      {/* Tier explanation */}
      <div className="card p-5">
        <h3 className="text-sm font-semibold text-slate-800 mb-3">Authority tier explanation</h3>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {([
            { tier: "tier1" as const, text: "Peer-reviewed papers (RCTs, systematic reviews)" },
            { tier: "tier2" as const, text: "Global guidelines (WHO)" },
            { tier: "tier3" as const, text: "India-specific guidelines (ICMR, AIIMS)" },
            { tier: "tier4" as const, text: "Review articles and secondary literature" },
          ]).map(({ tier, text }) => {
            const t = AUTHORITY_TIERS[tier];
            return (
              <div key={tier} className="flex items-start gap-3 rounded-lg border border-slate-200 p-3">
                <span className="w-3 h-3 rounded-full mt-1" style={{ background: t.color }} />
                <div>
                  <p className="text-sm font-semibold text-slate-800">{t.label}</p>
                  <p className="text-xs text-slate-500 mt-0.5">{text}</p>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
