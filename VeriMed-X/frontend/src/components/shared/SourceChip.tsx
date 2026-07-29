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
    <span className="inline-flex items-center gap-1.5 bg-slate-50 border border-slate-200 rounded-lg px-2.5 py-1 text-xs text-slate-600 m-0.5">
      <span style={{ color }} className="font-bold" aria-label={role}>
        {role === "supporting" ? "↑" : "↓"}
      </span>
      <span className="font-medium">{source.source_name}</span>
      {source.year != null && (
        <span className="text-slate-400">({source.year})</span>
      )}
      <span className="text-slate-300">·</span>
      <span className="text-slate-500">{pct(source.authority_score)} authority</span>
      {href && (
        <a
          href={href}
          target="_blank"
          rel="noreferrer"
          className="text-blue-600 hover:underline ml-0.5"
          title="Open source"
        >
          ↗
        </a>
      )}
    </span>
  );
}
