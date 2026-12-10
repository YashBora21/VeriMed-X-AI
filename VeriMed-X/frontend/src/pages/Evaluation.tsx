// Evaluation — 4 KPI cards, donut (verdict distribution), bar chart
// (confidence by verdict), horizontal bar (top sources), safety miss.

import { Bar, BarChart, CartesianGrid, Cell, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { AlertTriangle, ShieldCheck } from "lucide-react";
import { useMetrics } from "@/hooks/useApi";
import { VERDICT_COLORS, type VerdictKey } from "@/constants/colors";
import { pct } from "@/lib/utils";

export function EvaluationPage() {
  const { data, isLoading, isError, error } = useMetrics();

  if (isLoading) {
    return <div className="border-2 border-[#3F3F46] p-8 text-sm font-bold uppercase tracking-widest text-[#A1A1AA]">Loading metrics…</div>;
  }
  if (isError) {
    return (
      <div className="border-2 border-[#ef4444] p-8 text-sm text-[#ef4444]">
        Failed: {(error as Error).message}
      </div>
    );
  }
  if (!data) return null;

  const totalClaims     = data.total_claims;
  const totalSessions   = data.total_sessions;
  const missRate        = data.safety_miss.miss_rate_pct;
  const meanConf        = data.confidence_by_verdict.length
    ? data.confidence_by_verdict.reduce((acc, x) => acc + x.mean_confidence * x.n, 0)
      / Math.max(1, data.confidence_by_verdict.reduce((acc, x) => acc + x.n, 0))
    : 0;

  const verdictDonut = data.verdict_distribution.map((v) => ({
    name:  v.verdict,
    value: v.count,
    pct:   v.pct,
    color: VERDICT_COLORS[v.verdict as VerdictKey]?.badge ?? "#A1A1AA",
  }));

  const confByVerdict = data.confidence_by_verdict.map((x) => ({
    verdict: x.verdict,
    mean:    x.mean_confidence,
    color:   VERDICT_COLORS[x.verdict as VerdictKey]?.badge ?? "#A1A1AA",
  }));

  const tooltipStyle = {
    backgroundColor: "#09090B",
    border: "2px solid #DFE104",
    borderRadius: "0px",
    color: "#FAFAFA",
    fontSize: "12px",
  };

  return (
    <div className="space-y-12">
      {/* KPIs */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-px bg-[#3F3F46] border-2 border-[#3F3F46]">
        <Kpi label="Total claims"       value={totalClaims.toLocaleString()} />
        <Kpi label="Total sessions"     value={totalSessions.toLocaleString()} />
        <Kpi
          label="Safety miss rate"
          value={missRate == null ? "—" : pct(missRate, 1)}
          tone={missRate == null ? "neutral" : missRate > 10 ? "bad" : missRate > 5 ? "warn" : "good"}
        />
        <Kpi label="Mean confidence"    value={pct(meanConf, 1)} />
      </div>

      {/* Donut + Bar */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-px bg-[#3F3F46] border-2 border-[#3F3F46]">
        <div className="bg-[#09090B] p-8">
          <h3 className="text-xl font-bold uppercase tracking-tighter text-[#FAFAFA] mb-4">
            Verdict distribution
          </h3>
          {verdictDonut.every((d) => d.value === 0) ? (
            <EmptyChart msg="No claims yet — run a query to populate metrics." />
          ) : (
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={verdictDonut}
                    dataKey="value"
                    nameKey="name"
                    innerRadius={60}
                    outerRadius={100}
                    paddingAngle={2}
                  >
                    {verdictDonut.map((d, i) => <Cell key={i} fill={d.color} />)}
                  </Pie>
                  <Tooltip
                    contentStyle={tooltipStyle}
                    formatter={(v: number, _n, p) => [`${v} (${(p.payload as { pct: number }).pct}%)`, (p.payload as { name: string }).name]}
                  />
                </PieChart>
              </ResponsiveContainer>
            </div>
          )}
          <div className="mt-4 pt-4 border-t-2 border-[#3F3F46] flex flex-wrap gap-4 text-xs font-bold uppercase tracking-wider">
            {verdictDonut.map((d) => (
              <div key={d.name} className="flex items-center gap-2">
                <span className="w-2.5 h-2.5 shrink-0" style={{ background: d.color }} />
                <span className="text-[#FAFAFA]">{d.name}</span>
                <span className="text-[#A1A1AA]">({d.value})</span>
              </div>
            ))}
          </div>
        </div>

        <div className="bg-[#09090B] p-8">
          <h3 className="text-xl font-bold uppercase tracking-tighter text-[#FAFAFA] mb-4">
            Mean confidence by verdict
          </h3>
          {confByVerdict.length === 0 ? (
            <EmptyChart msg="No confidence data yet." />
          ) : (
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={confByVerdict} margin={{ top: 10, right: 10, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#3F3F46" />
                  <XAxis dataKey="verdict" tick={{ fontSize: 11, fill: "#A1A1AA" }} />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: "#A1A1AA" }} />
                  <Tooltip contentStyle={tooltipStyle} formatter={(v: number) => pct(v, 2)} />
                  <Bar dataKey="mean" radius={[0, 0, 0, 0]}>
                    {confByVerdict.map((d, i) => <Cell key={i} fill={d.color} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      {/* Top sources — horizontal bar */}
      <div className="border-2 border-[#3F3F46] bg-[#09090B] p-8">
        <h3 className="text-xl font-bold uppercase tracking-tighter text-[#FAFAFA] mb-4">
          Top retrieved sources
        </h3>
        {data.top_sources.length === 0 ? (
          <EmptyChart msg="No source data yet." />
        ) : (
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={data.top_sources}
                layout="vertical"
                margin={{ top: 10, right: 30, left: 80, bottom: 0 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#3F3F46" />
                <XAxis type="number" tick={{ fontSize: 11, fill: "#A1A1AA" }} />
                <YAxis type="category" dataKey="source_name" tick={{ fontSize: 11, fill: "#FAFAFA" }} width={140} />
                <Tooltip
                  contentStyle={tooltipStyle}
                  formatter={(v: number, _n, p) => {
                    const auth = (p.payload as { mean_authority: number }).mean_authority;
                    return [`${v} retrievals · ${pct(auth)} authority`, "Source"];
                  }}
                />
                <Bar dataKey="retrieval_count" fill="#DFE104" radius={[0, 0, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>

      {/* Safety miss */}
      <div className="border-2 border-[#3F3F46] bg-[#09090B] p-8">
        <h3 className="text-xl font-bold uppercase tracking-tighter text-[#FAFAFA] mb-3 flex items-center gap-2">
          <ShieldCheck size={20} className="text-[#DFE104]" /> Safety miss analysis
        </h3>
        <p className="text-lg text-[#A1A1AA] max-w-3xl leading-tight">
          Priority claims (dosage, contraindication, interaction) that have no supporting evidence
          are counted as <span className="font-bold text-[#FAFAFA]">safety misses</span> — the system must
          flag them, not just classify as INSUFFICIENT.
        </p>
        <div className="mt-6 grid grid-cols-1 sm:grid-cols-3 gap-px bg-[#3F3F46] border-2 border-[#3F3F46]">
          <Mini label="Priority claims"   value={data.safety_miss.total_priority_claims.toString()} />
          <Mini label="Safety misses"     value={data.safety_miss.safety_misses.toString()} />
          <Mini
            label="Miss rate"
            value={missRate == null ? "—" : pct(missRate, 1)}
            tone={missRate == null ? "neutral" : missRate > 10 ? "bad" : missRate > 5 ? "warn" : "good"}
          />
        </div>
        {missRate != null && missRate > 5 && (
          <div className="mt-6 flex items-start gap-3 border-2 border-[#DFE104] border-l-8 p-4 text-sm text-[#FAFAFA]">
            <AlertTriangle size={18} className="shrink-0 mt-0.5 text-[#DFE104]" />
            <p>
              Safety miss rate is above the 5% comfort threshold. Review the
              contradiction / no-evidence cases in the Session History page.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}

function Kpi({ label, value, tone }: { label: string; value: string; tone?: "good" | "warn" | "bad" | "neutral" }) {
  const toneClass = {
    good: "text-[#22c55e]",
    warn: "text-[#DFE104]",
    bad:  "text-[#ef4444]",
    neutral: "text-[#FAFAFA]",
  }[tone ?? "neutral"];
  return (
    <div className="bg-[#09090B] p-6 md:p-8 group hover:bg-[#DFE104] transition-colors duration-300">
      <p className="text-xs font-bold text-[#A1A1AA] group-hover:text-black uppercase tracking-widest transition-colors duration-300">{label}</p>
      <p className={`text-4xl md:text-5xl font-bold tracking-tighter mt-2 group-hover:text-black transition-colors duration-300 ${toneClass}`}>{value}</p>
    </div>
  );
}

function Mini({ label, value, tone }: { label: string; value: string; tone?: "good" | "warn" | "bad" | "neutral" }) {
  const toneClass = {
    good: "text-[#22c55e]",
    warn: "text-[#DFE104]",
    bad:  "text-[#ef4444]",
    neutral: "text-[#FAFAFA]",
  }[tone ?? "neutral"];
  return (
    <div className="bg-[#09090B] p-6">
      <p className="text-xs font-bold text-[#A1A1AA] uppercase tracking-widest">{label}</p>
      <p className={`text-3xl font-bold tracking-tighter mt-2 ${toneClass}`}>{value}</p>
    </div>
  );
}

function EmptyChart({ msg }: { msg: string }) {
  return <div className="h-72 flex items-center justify-center text-sm font-bold uppercase tracking-wider text-[#A1A1AA]">{msg}</div>;
}
