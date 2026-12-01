import { Link } from "react-router-dom";
import type { PlayerComp, ShapFactor, TierProbability } from "./api";

const TIER_PILL: Record<number, string> = {
  1: "bg-emerald-50 text-emerald-700 ring-emerald-600/20",
  2: "bg-sky-50 text-sky-700 ring-sky-600/20",
  3: "bg-indigo-50 text-indigo-700 ring-indigo-600/20",
  4: "bg-amber-50 text-amber-700 ring-amber-600/20",
  5: "bg-rose-50 text-rose-700 ring-rose-600/20",
};

const TIER_BAR: Record<number, string> = {
  1: "bg-emerald-500",
  2: "bg-sky-500",
  3: "bg-indigo-500",
  4: "bg-amber-500",
  5: "bg-rose-500",
};

const FEATURE_LABELS: Record<string, string> = {
  draft_age: "Draft age",
  positional_size_delta: "Size vs. position",
  min_pct: "Minutes played",
  usg_pct: "Usage",
  ts_pct: "True shooting",
  fg3a_per_fga: "3-point rate",
  orb_pct: "Offensive rebounding",
  drb_pct: "Defensive rebounding",
  ast_pct: "Assists",
  to_pct: "Turnovers",
  blk_pct: "Blocks",
  stl_pct: "Steals",
  ftr: "Free-throw rate",
  ft_pct: "Free-throw percentage",
  obpm: "Offensive BPM",
  dbpm: "Defensive BPM",
};

export function fixed(value: number | null | undefined, digits = 1): string {
  return value === null || value === undefined ? "—" : value.toFixed(digits);
}

export function pct(value: number | null | undefined, digits = 1): string {
  return value === null || value === undefined ? "—" : `${(value * 100).toFixed(digits)}%`;
}

export function formatHeight(inches: number | null | undefined): string {
  return inches === null || inches === undefined ? "—" : `${Math.floor(inches / 12)}'${inches % 12}"`;
}

export function starProbability(tiers: TierProbability[]): number {
  return tiers.filter((tier) => tier.tier <= 2).reduce((sum, tier) => sum + tier.probability, 0);
}

export function bustRisk(tiers: TierProbability[]): number {
  return tiers.find((tier) => tier.tier === 5)?.probability ?? 0;
}

export function TierPill({ tier, label }: { tier: number; label: string }) {
  const tone = TIER_PILL[tier] ?? "bg-zinc-50 text-zinc-600 ring-zinc-500/20";
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-xs font-medium ring-1 ring-inset ${tone}`}
    >
      <span className="font-semibold">T{tier}:</span>
      {label}
    </span>
  );
}

export function TierBars({ tiers, highlight }: { tiers: TierProbability[]; highlight?: number }) {
  return (
    <div className="space-y-2.5">
      {tiers.map((tier) => (
        <div key={tier.tier} className="flex items-center gap-3">
          <span className="w-28 shrink-0 text-xs text-zinc-500">{tier.tier_label}</span>
          <div className="h-2 flex-1 overflow-hidden rounded-full bg-zinc-100">
            <div
              className={`h-full rounded-full ${TIER_BAR[tier.tier] ?? "bg-zinc-400"}`}
              style={{ width: `${Math.max(tier.probability * 100, 0)}%` }}
            />
          </div>
          <span
            className={`w-12 text-right text-xs tabular-nums ${
              tier.tier === highlight ? "font-semibold text-zinc-900" : "text-zinc-500"
            }`}
          >
            {(tier.probability * 100).toFixed(1)}%
          </span>
        </div>
      ))}
    </div>
  );
}

export function FactorList({ factors, tone }: { factors: ShapFactor[]; tone: "positive" | "negative" }) {
  if (factors.length === 0) return <p className="text-sm text-zinc-500">None.</p>;
  return (
    <ul className="divide-y divide-zinc-100">
      {factors.map((factor) => (
        <li key={factor.feature_name} className="flex items-baseline justify-between gap-3 py-1.5">
          <span className="text-sm text-zinc-700">{FEATURE_LABELS[factor.feature_name] ?? factor.feature_name}</span>
          <span className="flex items-baseline gap-2 text-sm tabular-nums">
            <span className="text-zinc-500">{factor.feature_value}</span>
            <span className={tone === "positive" ? "text-emerald-600" : "text-rose-600"}>
              {factor.shap_value > 0 ? "+" : ""}
              {factor.shap_value}
            </span>
            <span className="w-14 text-right text-xs text-zinc-400">{factor.contribution_sigma}</span>
          </span>
        </li>
      ))}
    </ul>
  );
}

export function CompsList({ comps }: { comps: PlayerComp[] }) {
  return (
    <ul className="divide-y divide-zinc-100">
      {comps.map((comp) => (
        <li key={comp.prospect_id ?? `${comp.player_name}-${comp.overall_pick ?? "x"}`} className="flex items-center justify-between gap-3 py-2">
          <div>
            <Link
              to={`/prospects/${comp.prospect_id ?? encodeURIComponent(comp.player_name)}`}
              className="text-sm font-medium text-zinc-900 hover:text-emerald-700"
            >
              {comp.player_name}
            </Link>
            <p className="text-xs text-zinc-500">
              {comp.college_team}
              {comp.draft_year ? ` · ${comp.draft_year} · pick ${comp.overall_pick ?? "—"}` : " · undrafted"}
            </p>
          </div>
          <div className="text-right">
            <p className="text-sm font-medium tabular-nums text-zinc-900">
              {(comp.similarity_score * 100).toFixed(0)}%
            </p>
            <p className="text-xs text-zinc-500">{comp.actual_tier_label}</p>
          </div>
        </li>
      ))}
    </ul>
  );
}

export function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <dt className="text-xs uppercase tracking-wide text-zinc-500">{label}</dt>
      <dd className="mt-0.5 text-lg font-semibold tabular-nums text-zinc-900">{value}</dd>
    </div>
  );
}

export function Slider(props: {
  label: string;
  value: number;
  display: string;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
}) {
  return (
    <label className="block">
      <span className="flex items-baseline justify-between gap-2">
        <span className="text-sm text-zinc-600">{props.label}</span>
        <span className="text-sm font-medium tabular-nums text-zinc-900">{props.display}</span>
      </span>
      <input
        type="range"
        min={props.min}
        max={props.max}
        step={props.step}
        value={props.value}
        onChange={(event) => props.onChange(Number(event.target.value))}
        className="mt-1.5 w-full accent-emerald-600"
      />
    </label>
  );
}

export function Loading({ label }: { label: string }) {
  return <p className="animate-pulse text-sm text-zinc-400">{label}…</p>;
}

export function ErrorBox({ message }: { message: string }) {
  return (
    <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">{message}</div>
  );
}
