// SourceChip — small chip showing one evidence source, with a role
// arrow (↑ supporting / ↓ contradicting) and a PMID/URL link.

import type { EvidenceSource } from "@/types/api";
import { pct } from "@/lib/utils";

interface Props {
  source: EvidenceSource;
  role: "supporting" | "contradicting";
}

export function SourceChip({ source, role }: Props) {
  const color = role === "supporting" ? "#16a34a" : "#dc2626";
  const href = source.pmid
    ? `https://pubmed.ncbi.nlm.nih.gov/${source.pmid}`
    : source.url ?? null;

  return (
    <span className="inline-flex items-center gap-1.5 bg-[#09090B] border-2 border-[#3F3F46] rounded-none px-3 py-1.5 text-xs text-[#A1A1AA] m-0.5 transition-colors duration-300 hover:border-[#DFE104]">
      <span style={{ color }} className="font-bold" aria-label={role}>
        {role === "supporting" ? "↑" : "↓"}
      </span>
      <span className="font-bold uppercase tracking-tight text-[#FAFAFA]">{source.source_name}</span>
      {source.year != null && (
        <span className="text-[#A1A1AA]">({source.year})</span>
      )}
      <span className="text-[#3F3F46]">·</span>
      <span className="text-[#A1A1AA]">{pct(source.authority_score)} authority</span>
      {href && (
        <a
          href={href}
          target="_blank"
          rel="noreferrer"
          className="text-[#DFE104] font-bold hover:underline ml-0.5"
          title="Open source"
        >
          ↗
        </a>
      )}
    </span>
  );
}
