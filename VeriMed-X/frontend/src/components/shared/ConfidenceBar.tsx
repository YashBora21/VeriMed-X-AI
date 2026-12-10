// ConfidenceBar — timeline-style bar that fills to score% and colours
// by confidence band.

import { confidenceColor } from "@/constants/colors";
import { pct } from "@/lib/utils";

interface Props {
  score: number;
  showLabel?: boolean;
  height?: "thin" | "normal";
}

export function ConfidenceBar({ score, showLabel = true, height = "thin" }: Props) {
  const color = confidenceColor(score);
  const value = pct(score);
  return (
    <div className="w-full">
      {showLabel && (
        <div className="mb-1.5 flex items-center justify-between">
          <span className="mono text-[11px] uppercase tracking-[0.08em]" style={{ color }}>
            {value} confidence
          </span>
        </div>
      )}
      <div
        className="w-full overflow-hidden"
        style={{
          height: height === "thin" ? 4 : 6,
          background: "var(--track)",
          borderRadius: 2,
        }}
      >
        <div
          className="h-full transition-all duration-300"
          style={{ width: `${Math.round(score * 100)}%`, background: color, borderRadius: 2 }}
        />
      </div>
    </div>
  );
}
