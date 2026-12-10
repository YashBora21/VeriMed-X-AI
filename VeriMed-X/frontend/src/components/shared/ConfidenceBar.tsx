// ConfidenceBar — horizontal bar that fills to score% and colours
// by confidence band (green >= 0.80, amber >= 0.60, red below).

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
        <div className="flex items-center justify-between text-xs mb-1.5">
          <span style={{ color }} className="font-bold uppercase tracking-wider">
            {value} confidence
          </span>
        </div>
      )}
      <div
        className={`${height === "thin" ? "h-1.5" : "h-2.5"} w-full rounded-none bg-[#27272A] overflow-hidden`}
      >
        <div
          className="h-full rounded-none transition-all duration-300"
          style={{ width: `${Math.round(score * 100)}%`, background: color }}
        />
      </div>
    </div>
  );
}
