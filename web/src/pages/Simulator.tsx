import { useEffect, useState } from "react";
import type { ReactNode } from "react";
import type { SimulatorForm, SimulatorResponse } from "../api";
import { postJson } from "../api";
import {
  CompsList,
  ErrorBox,
  Loading,
  Slider,
  Stat,
  TierBars,
  TierPill,
  bustRisk,
  formatHeight,
  starProbability,
} from "../components";

const DEFAULTS: SimulatorForm = {
  primary_position: "W",
  height_inches: 80,
  draft_age: 19.5,
  min_pct: 75,
  usg_pct: 26,
  ts_pct: 0.58,
  fg3a_per_fga: 0.4,
  orb_pct: 5,
  drb_pct: 16,
  ast_pct: 16,
  to_pct: 13,
  blk_pct: 2,
  stl_pct: 2.2,
  ftr: 30,
  ft_pct: 0.7,
  obpm: 4,
  dbpm: 1,
};

const POSITIONS: { value: SimulatorForm["primary_position"]; label: string }[] = [
  { value: "G", label: "Guard" },
  { value: "W", label: "Wing" },
  { value: "F", label: "Forward" },
  { value: "C", label: "Center" },
];

type SliderKey = Exclude<keyof SimulatorForm, "primary_position">;

type SliderSpec = {
  key: SliderKey;
  label: string;
  min: number;
  max: number;
  step: number;
  display: (value: number) => string;
};

const whole = (value: number) => value.toFixed(0);
const oneDecimal = (value: number) => value.toFixed(1);
const percent = (value: number) => `${(value * 100).toFixed(0)}%`;
const percentOne = (value: number) => `${(value * 100).toFixed(1)}%`;

const GROUPS: { title: string; sliders: SliderSpec[] }[] = [
  {
    title: "Frame & role",
    sliders: [
      {
        key: "height_inches",
        label: "Height",
        min: 65,
        max: 92,
        step: 1,
        display: (value) => `${value}" (${formatHeight(value)})`,
      },
      { key: "draft_age", label: "Draft age", min: 17, max: 26, step: 0.5, display: oneDecimal },
      { key: "min_pct", label: "Minutes played", min: 10, max: 100, step: 1, display: (v) => `${whole(v)}%` },
      { key: "usg_pct", label: "Usage", min: 5, max: 40, step: 1, display: whole },
    ],
  },
  {
    title: "Shooting",
    sliders: [
      { key: "ts_pct", label: "True shooting", min: 0.35, max: 0.75, step: 0.01, display: percentOne },
      { key: "fg3a_per_fga", label: "3-point rate", min: 0, max: 1, step: 0.05, display: percent },
      { key: "ftr", label: "Free-throw rate", min: 5, max: 150, step: 1, display: whole },
      { key: "ft_pct", label: "Free-throw percentage", min: 0.4, max: 0.95, step: 0.01, display: percent },
    ],
  },
  {
    title: "Playmaking",
    sliders: [
      { key: "ast_pct", label: "Assists", min: 0, max: 40, step: 1, display: oneDecimal },
      { key: "to_pct", label: "Turnovers", min: 2, max: 30, step: 1, display: oneDecimal },
    ],
  },
  {
    title: "Defense & impact",
    sliders: [
      { key: "orb_pct", label: "Offensive rebounding", min: 0, max: 15, step: 0.5, display: oneDecimal },
      { key: "drb_pct", label: "Defensive rebounding", min: 0, max: 30, step: 1, display: oneDecimal },
      { key: "blk_pct", label: "Blocks", min: 0, max: 10, step: 0.5, display: oneDecimal },
      { key: "stl_pct", label: "Steals", min: 0, max: 5, step: 0.1, display: oneDecimal },
      { key: "obpm", label: "Offensive BPM", min: -5, max: 15, step: 0.5, display: oneDecimal },
      { key: "dbpm", label: "Defensive BPM", min: -5, max: 10, step: 0.5, display: oneDecimal },
    ],
  },
];

function Group({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div>
      <h2 className="mb-3 text-xs font-semibold uppercase tracking-wide text-zinc-500">{title}</h2>
      <div className="grid gap-x-8 gap-y-4 sm:grid-cols-2">{children}</div>
    </div>
  );
}

export default function Simulator() {
  const [form, setForm] = useState<SimulatorForm>(DEFAULTS);
  const [result, setResult] = useState<SimulatorResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    const timer = setTimeout(() => {
      postJson<SimulatorResponse>("/api/v1/simulator?k=5", form, controller.signal)
        .then((data) => {
          setResult(data);
          setError(null);
        })
        .catch((failure: unknown) => {
          if ((failure as { name?: string }).name === "AbortError") return;
          setResult(null);
          setError(failure instanceof Error ? failure.message : String(failure));
        });
    }, 300);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [form]);

  const set =
    <K extends keyof SimulatorForm>(key: K) =>
    (value: SimulatorForm[K]) =>
      setForm((current) => ({ ...current, [key]: value }));

  const tiers = result?.prediction.tier_probabilities ?? [];

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Simulator</h1>
          <p className="mt-1 text-sm text-zinc-500">
            Build a hypothetical college season and see the model&apos;s projected career tier.
          </p>
        </div>
        <button
          type="button"
          onClick={() => setForm(DEFAULTS)}
          className="rounded-md border border-zinc-300 bg-white px-3 py-1.5 text-sm text-zinc-700 hover:bg-zinc-50"
        >
          Reset
        </button>
      </header>

      <div className="grid gap-6 lg:grid-cols-3">
        <section className="space-y-6 rounded-xl border border-zinc-200 bg-white p-5 lg:col-span-2">
          <div>
            <h2 className="mb-3 text-xs font-semibold uppercase tracking-wide text-zinc-500">Position</h2>
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
              {POSITIONS.map((position) => (
                <button
                  key={position.value}
                  type="button"
                  onClick={() => set("primary_position")(position.value)}
                  className={`rounded-md border px-2 py-1.5 text-sm font-medium transition ${
                    form.primary_position === position.value
                      ? "border-zinc-900 bg-zinc-900 text-white"
                      : "border-zinc-200 bg-zinc-50 text-zinc-600 hover:bg-zinc-100 hover:text-zinc-900"
                  }`}
                >
                  {position.label}
                </button>
              ))}
            </div>
          </div>

          {GROUPS.map((group) => (
            <Group key={group.title} title={group.title}>
              {group.sliders.map((slider) => (
                <Slider
                  key={slider.key}
                  label={slider.label}
                  value={form[slider.key]}
                  display={slider.display(form[slider.key])}
                  min={slider.min}
                  max={slider.max}
                  step={slider.step}
                  onChange={set(slider.key)}
                />
              ))}
            </Group>
          ))}
        </section>

        <aside className="space-y-6 self-start lg:sticky lg:top-20">
          <section className="rounded-xl border border-zinc-200 bg-white p-5">
            <div className="mb-4 flex items-center justify-between gap-3">
              <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">Projection</h2>
              {result && (
                <TierPill tier={result.prediction.projected_tier} label={result.prediction.projected_tier_label} />
              )}
            </div>
            {error && <ErrorBox message={error} />}
            {!result && !error && <Loading label="Scoring" />}
            {result && (
              <>
                <TierBars tiers={tiers} highlight={result.prediction.projected_tier} />
                <dl className="mt-4 grid grid-cols-3 gap-3 border-t border-zinc-100 pt-4">
                  <Stat label="z" value={result.prediction.projected_z.toFixed(2)} />
                  <Stat label="Star" value={`${(starProbability(tiers) * 100).toFixed(0)}%`} />
                  <Stat label="Bust" value={`${(bustRisk(tiers) * 100).toFixed(0)}%`} />
                </dl>
              </>
            )}
          </section>

          <section className="rounded-xl border border-zinc-200 bg-white p-5">
            <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">Comps</h2>
            <p className="mt-1 text-xs text-zinc-500">Closest historical college profiles.</p>
            {result ? <CompsList comps={result.comparisons} /> : <p className="mt-3 text-sm text-zinc-500">—</p>}
          </section>
        </aside>
      </div>
    </div>
  );
}
