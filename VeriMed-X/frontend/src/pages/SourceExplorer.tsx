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
    <div className="space-y-12">
      <div className="border-2 border-[#3F3F46] bg-[#09090B] p-8 md:p-12">
        <h3 className="text-2xl md:text-3xl font-bold uppercase tracking-tighter text-[#FAFAFA] mb-3">
          Knowledge sources in VeriMed-X corpus
        </h3>
        <p className="text-lg md:text-xl text-[#A1A1AA] max-w-3xl leading-tight">
          VeriMed-X retrieves evidence from four authority tiers. Higher tiers
          carry more weight in the conflict resolver; the brief specifies the
          bands below.
        </p>
      </div>

      {isError && <div className="border-2 border-[#ef4444] p-6 text-sm text-[#ef4444]">Failed: {(error as Error).message}</div>}
      {isLoading && <div className="border-2 border-[#3F3F46] p-8 text-sm font-bold uppercase tracking-widest text-[#A1A1AA]">Loading metrics…</div>}

      <div className="grid grid-cols-1 md:grid-cols-2 gap-px bg-[#3F3F46] border-2 border-[#3F3F46]">
        {(Object.keys(AUTHORITY_TIERS) as AuthorityTierKey[]).map((k, idx) => {
          const tier = AUTHORITY_TIERS[k];
          const desc = TIER_DESCRIPTIONS[k];
          const live = tierCounts[k];
          return (
            <div
              key={k}
              className="bg-[#09090B] p-8 md:p-12 group hover:bg-[#DFE104] transition-colors duration-300"
            >
              <div className="flex items-start justify-between gap-4">
                <span
                  aria-hidden="true"
                  className="text-[5rem] font-bold leading-none text-[#27272A] group-hover:text-black/25 transition-colors duration-300"
                >
                  {String(idx + 1).padStart(2, "0")}
                </span>
                <div
                  className="w-12 h-12 border-2 border-[#3F3F46] group-hover:border-black flex items-center justify-center text-xl shrink-0"
                  style={{ background: tier.color, color: "#09090B" }}
                  aria-hidden="true"
                >
                  {desc.emoji}
                </div>
              </div>

              <p className="mt-6 text-2xl md:text-3xl font-bold uppercase tracking-tighter text-[#FAFAFA] group-hover:text-black transition-colors duration-300">
                {desc.name}
              </p>
              <p className="text-xs font-bold uppercase tracking-widest text-[#DFE104] group-hover:text-black mt-1 transition-colors duration-300">
                {tier.label}
              </p>
              <p className="text-lg text-[#A1A1AA] group-hover:text-black/80 mt-3 leading-tight transition-colors duration-300">
                {desc.description}
              </p>
              <div className="mt-6 pt-4 border-t-2 border-[#3F3F46] group-hover:border-black/20 flex items-center gap-4 text-xs font-bold uppercase tracking-wider text-[#A1A1AA] group-hover:text-black transition-colors duration-300">
                <span>
                  <span className="text-[#FAFAFA] group-hover:text-black">{live.retrievals.toLocaleString()}</span> retrievals
                </span>
                <span>·</span>
                <span>
                  <span className="text-[#DFE104] group-hover:text-black">{pct(live.meanAuthority || tier.min, 2)}</span> mean authority
                </span>
              </div>
            </div>
          );
        })}
      </div>

      {/* Tier explanation */}
      <div className="border-2 border-[#3F3F46] bg-[#09090B] p-8 md:p-12">
        <h3 className="text-2xl font-bold uppercase tracking-tighter text-[#FAFAFA] mb-6">
          Authority tier explanation
        </h3>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-px bg-[#3F3F46] border-2 border-[#3F3F46]">
          {([
            { tier: "tier1" as const, text: "Peer-reviewed papers (RCTs, systematic reviews)" },
            { tier: "tier2" as const, text: "Global guidelines (WHO)" },
            { tier: "tier3" as const, text: "India-specific guidelines (ICMR, AIIMS)" },
            { tier: "tier4" as const, text: "Review articles and secondary literature" },
          ]).map(({ tier, text }) => {
            const t = AUTHORITY_TIERS[tier];
            return (
              <div key={tier} className="flex items-start gap-4 bg-[#09090B] p-6">
                <span className="w-3 h-3 mt-1 shrink-0" style={{ background: t.color }} />
                <div>
                  <p className="text-sm font-bold uppercase tracking-wider text-[#FAFAFA]">{t.label}</p>
                  <p className="text-base text-[#A1A1AA] mt-1">{text}</p>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
