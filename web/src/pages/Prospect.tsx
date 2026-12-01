import { Link, useParams } from "react-router-dom";
import type { PredictionResponse, ProspectDetail, SimilarityResponse } from "../api";
import { useApi } from "../api";
import {
  CompsList,
  ErrorBox,
  FactorList,
  Loading,
  Stat,
  TierBars,
  TierPill,
  bustRisk,
  fixed,
  formatHeight,
  pct,
  starProbability,
} from "../components";

export default function Prospect() {
  const { id } = useParams<{ id: string }>();
  const detail = useApi<ProspectDetail>(id ? `/api/v1/prospects/${id}` : null);
  const prediction = useApi<PredictionResponse>(id ? `/api/v1/prospects/${id}/predict` : null);
  const comps = useApi<SimilarityResponse>(id ? `/api/v1/prospects/${id}/comparisons?k=5` : null);

  const player = detail.data;
  const draft = player?.draft_pick ?? null;
  const seasons = [...(player?.college_seasons ?? [])].reverse();
  const latest = seasons[0];
  const outcome = player?.nba_outcome ?? null;
  const tiers = prediction.data?.tier_probabilities ?? [];

  return (
    <div className="space-y-6">
      <Link to="/" className="text-sm text-zinc-500 hover:text-zinc-900">
        ← Big board
      </Link>

      {detail.error && <ErrorBox message={detail.error} />}
      {!player && !detail.error && <Loading label="Loading prospect" />}

      {player && (
        <>
          <header>
            <h1 className="text-2xl font-semibold tracking-tight">{player.player_name}</h1>
            <p className="mt-1 text-sm text-zinc-500">
              {[
                player.primary_position,
                formatHeight(player.height_inches),
                latest?.college_team,
                draft ? `${draft.draft_year} · pick ${draft.overall_pick}` : "undrafted",
                draft?.drafting_team,
              ]
                .filter(Boolean)
                .join(" · ")}
            </p>
          </header>

          <div className="grid gap-6 lg:grid-cols-3">
            <div className="space-y-6 lg:col-span-2">
              <section className="rounded-xl border border-zinc-200 bg-white p-5">
                <div className="mb-4 flex items-center justify-between gap-3">
                  <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">Model projection</h2>
                  {prediction.data && (
                    <TierPill tier={prediction.data.projected_tier} label={prediction.data.projected_tier_label} />
                  )}
                </div>
                {prediction.error && <ErrorBox message={prediction.error} />}
                {!prediction.data && !prediction.error && <Loading label="Scoring" />}
                {prediction.data && (
                  <TierBars tiers={prediction.data.tier_probabilities} highlight={prediction.data.projected_tier} />
                )}
              </section>

              <section className="rounded-xl border border-zinc-200 bg-white p-5">
                <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">Why this score</h2>
                <p className="mt-1 text-xs text-zinc-500">
                  TreeSHAP contribution to the projected z-score, next to the player&apos;s value for that feature.
                </p>
                {!prediction.data && !prediction.error && <Loading label="Explaining" />}
                {prediction.data && (
                  <div className="mt-4 grid gap-6 sm:grid-cols-2">
                    <div>
                      <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-emerald-700">Helping</h3>
                      <FactorList factors={prediction.data.top_positive_factors} tone="positive" />
                    </div>
                    <div>
                      <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-rose-700">Hurting</h3>
                      <FactorList factors={prediction.data.top_negative_factors} tone="negative" />
                    </div>
                  </div>
                )}
              </section>

              <section className="overflow-hidden rounded-xl border border-zinc-200 bg-white">
                <h2 className="border-b border-zinc-100 px-5 py-3 text-sm font-semibold text-zinc-700">
                  College seasons
                </h2>
                <div className="w-full overflow-x-auto">
                  <table className="w-full min-w-[620px] text-sm">
                    <thead>
                      <tr className="border-b border-zinc-200 text-left text-xs uppercase tracking-wide text-zinc-500">
                        <th className="whitespace-nowrap px-3 py-2 font-medium">Season</th>
                        <th className="whitespace-nowrap px-3 py-2 font-medium">Team</th>
                        <th className="whitespace-nowrap px-3 py-2 font-medium">Class</th>
                        <th className="whitespace-nowrap px-3 py-2 font-medium">Age</th>
                        <th className="whitespace-nowrap px-3 py-2 font-medium">BPM</th>
                        <th className="whitespace-nowrap px-3 py-2 font-medium">TS%</th>
                        <th className="whitespace-nowrap px-3 py-2 font-medium">USG</th>
                        <th className="whitespace-nowrap px-3 py-2 font-medium">AST</th>
                        <th className="whitespace-nowrap px-3 py-2 font-medium">TO</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-zinc-100">
                      {seasons.map((season) => (
                        <tr key={season.season}>
                          <td className="px-3 py-2 tabular-nums text-zinc-600">{season.season}</td>
                          <td className="px-3 py-2 text-zinc-600">{season.college_team}</td>
                          <td className="px-3 py-2 text-zinc-600">{season.class_year ?? "—"}</td>
                          <td className="px-3 py-2 tabular-nums text-zinc-600">{fixed(season.draft_age)}</td>
                          <td className="px-3 py-2 tabular-nums text-zinc-600">{fixed(season.bpm)}</td>
                          <td className="px-3 py-2 tabular-nums text-zinc-600">{pct(season.ts_pct)}</td>
                          <td className="px-3 py-2 tabular-nums text-zinc-600">{fixed(season.usg_pct)}</td>
                          <td className="px-3 py-2 tabular-nums text-zinc-600">{fixed(season.ast_pct)}</td>
                          <td className="px-3 py-2 tabular-nums text-zinc-600">{fixed(season.to_pct)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            </div>

            <div className="space-y-6">
              <section className="rounded-xl border border-zinc-200 bg-white p-5">
                <h2 className="mb-4 text-sm font-semibold uppercase tracking-wide text-zinc-500">At a glance</h2>
                <dl className="grid grid-cols-2 gap-4">
                  <Stat
                    label="Projected z"
                    value={prediction.data ? prediction.data.projected_z.toFixed(2) : "—"}
                  />
                  <Stat
                    label="Star %"
                    value={prediction.data ? `${(starProbability(tiers) * 100).toFixed(0)}%` : "—"}
                  />
                  <Stat label="Bust risk" value={prediction.data ? `${(bustRisk(tiers) * 100).toFixed(0)}%` : "—"} />
                  <Stat label="Draft pick" value={draft ? `#${draft.overall_pick}` : "—"} />
                </dl>
              </section>

              <section className="rounded-xl border border-zinc-200 bg-white p-5">
                <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">Comps</h2>
                <p className="mt-1 text-xs text-zinc-500">Closest historical college profiles.</p>
                {comps.error && <ErrorBox message={comps.error} />}
                {!comps.data && !comps.error && <Loading label="Finding comps" />}
                {comps.data && <CompsList comps={comps.data.comparisons} />}
              </section>

              {outcome && (
                <section className="rounded-xl border border-zinc-200 bg-white p-5">
                  <h2 className="mb-4 text-sm font-semibold uppercase tracking-wide text-zinc-500">Actual career</h2>
                  <dl className="grid grid-cols-2 gap-4">
                    <Stat label="Tier" value={`T${outcome.career_tier}: ${outcome.tier_label}`} />
                    <Stat label="Peak BPM" value={fixed(outcome.peak_bpm)} />
                    <Stat label="Peak VORP" value={fixed(outcome.peak_vorp)} />
                    <Stat label="Games" value={String(outcome.games_played)} />
                  </dl>
                </section>
              )}
            </div>
          </div>
        </>
      )}
    </div>
  );
}
