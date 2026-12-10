// SourceChip — pill showing one evidence source with a role dot and
// external link to the original article.

import type { EvidenceSource } from "@/types/api";
import { pct } from "@/lib/utils";

interface Props {
  source: EvidenceSource;
  role: "supporting" | "contradicting";
}

export function SourceChip({ source, role }: Props) {
  const color = role === "supporting" ? "var(--success)" : "var(--danger)";
  const href = source.pmid
    ? `https://pubmed.ncbi.nlm.nih.gov/${source.pmid}`
    : source.url ?? null;

  return (
    <span className="v-chip normal-case tracking-normal">
      <span className="dot" style={{ background: color }} aria-label={role} />
      <span className="font-medium text-[var(--text)]">{source.source_name}</span>
      {source.year != null && <span className="text-[var(--text-muted)]">({source.year})</span>}
      <span className="text-[var(--text-faint)]">·</span>
      <span>{pct(source.authority_score)} auth</span>
      {href && (
        <a
          href={href}
          target="_blank"
          rel="noreferrer"
          className="ml-0.5 font-medium text-[var(--accent-ink)] hover:underline"
          title="Open source"
        >
          ↗
        </a>
      )}
    </span>
  );
}
