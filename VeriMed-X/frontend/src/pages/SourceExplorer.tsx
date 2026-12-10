// SourceExplorer — authority-tier cards with live retrieval counts.

import { useMemo } from "react";
import { AUTHORITY_TIERS, type AuthorityTierKey } from "@/constants/roles";
import { useMetrics } from "@/hooks/useApi";
import { pct } from "@/lib/utils";

const TIER_DESCRIPTIONS: Record<AuthorityTierKey, { name: string; description: string; emoji: string }> = {
  tier1: { name: "PubMed", description: "Research papers, clinical trials, systematic reviews", emoji: "📄" },
  tier2: { name: "WHO", description: "Global clinical guidelines and disease reports", emoji: "🏥" },
  tier3: { name: "ICMR", description: "India-specific guidelines (Type 2 Diabetes, TB, etc.)", emoji: "🇮🇳" },
  tier4: { name: "Review Articles", description: "Secondary synthesis and expert opinion", emoji: "📚" },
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
      const tier: AuthorityTierKey =
        s.source_name === "PubMed" ? "tier1" :
        s.source_name === "WHO" ? "tier2" :
        s.source_name === "ICMR" ? "tier3" :
        "tier4";
      counts[tier].retrievals += s.retrieval_count;
      counts[tier].meanAuthority += s.mean_authority;
      counts[tier].n += 1;
    }
    for (const k of Object.keys(counts) as AuthorityTierKey[]) {
      counts[k].meanAuthority = counts[k].n > 0 ? counts[k].meanAuthority / counts[k].n : AUTHORITY_TIERS[k].min;
    }
    return counts;
  }, [data]);

  return (
    <div className="space-y-10">
      <div className="card p-6 md:p-10">
        <span className="eyebrow">Corpus</span>
        <h3 className="headline mt-3 text-[clamp(1.6rem,3vw,2.4rem)]">
          Knowledge sources in the VeriMed-X corpus
        </h3>
        <p className="mt-3 max-w-3xl text-[15px] leading-relaxed text-[var(--text-muted)]">
          VeriMed-X retrieves evidence from four authority tiers. Higher tiers
          carry more weight in the conflict resolver; the brief specifies the
          bands below.
        </p>
      </div>

      {isError && (
        <div className="card p-5 text-[13px]" style={{ borderColor: "var(--danger)", color: "var(--danger)" }}>
          Failed: {(error as Error).message}
        </div>
      )}
      {isLoading && (
        <div className="card p-6 text-[13px] text-[var(--text-muted)]">Loading metrics…</div>
      )}

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        {(Object.keys(AUTHORITY_TIERS) as AuthorityTierKey[]).map((k) => {
          const tier = AUTHORITY_TIERS[k];
          const desc = TIER_DESCRIPTIONS[k];
          const live = tierCounts[k];
          return (
            <div key={k} className="card ring-hover p-6 md:p-8">
              <div className="flex items-start justify-between gap-4">
                <span className="text-4xl" aria-hidden="true">{desc.emoji}</span>
                <span
                  className="h-2.5 w-2.5 rounded-full"
                  style={{ background: tier.color }}
                  aria-hidden="true"
                />
              </div>

              <p className="mt-5 text-[22px] font-medium tracking-tight text-[var(--text-strong)]">
                {desc.name}
              </p>
              <p className="mono mt-1 text-[10px] uppercase tracking-[0.08em] text-[var(--accent-ink)]">
                {tier.label}
              </p>
              <p className="mt-3 text-[14px] leading-relaxed text-[var(--text-muted)]">
                {desc.description}
              </p>
              <div
                className="mono mt-6 flex items-center gap-4 border-t pt-4 text-[11px] uppercase tracking-[0.05em] text-[var(--text-muted)]"
                style={{ borderColor: "var(--border)" }}
              >
                <span>
                  <span className="text-[var(--text)]">{live.retrievals.toLocaleString()}</span> retrievals
                </span>
                <span>·</span>
                <span>
                  <span style={{ color: "var(--accent-ink)" }}>{pct(live.meanAuthority || tier.min, 2)}</span> mean authority
                </span>
              </div>
            </div>
          );
        })}
      </div>

      <div className="card p-6 md:p-8">
        <h3 className="text-[15px] font-medium text-[var(--text-strong)]">Authority tier explanation</h3>
        <div
          className="mt-5 grid grid-cols-1 gap-px border md:grid-cols-2"
          style={{ background: "var(--border)", borderColor: "var(--border)" }}
        >
          {([
            { tier: "tier1" as const, text: "Peer-reviewed papers (RCTs, systematic reviews)" },
            { tier: "tier2" as const, text: "Global guidelines (WHO)" },
            { tier: "tier3" as const, text: "India-specific guidelines (ICMR, AIIMS)" },
            { tier: "tier4" as const, text: "Review articles and secondary literature" },
          ]).map(({ tier, text }) => {
            const t = AUTHORITY_TIERS[tier];
            return (
              <div key={tier} className="flex items-start gap-3 bg-[var(--surface)] p-5">
                <span className="mt-1 h-2 w-2 shrink-0 rounded-full" style={{ background: t.color }} />
                <div>
                  <p className="mono text-[11px] uppercase tracking-[0.06em] text-[var(--text)]">{t.label}</p>
                  <p className="mt-1 text-[13px] text-[var(--text-muted)]">{text}</p>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
