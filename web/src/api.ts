import { useEffect, useState } from "react";

const API = (import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8000").replace(/\/+$/, "");

export interface DraftInfo {
  draft_year: number;
  overall_pick: number;
  drafting_team: string | null;
}

export interface CareerOutcome {
  career_tier: number;
  tier_label: string;
  peak_bpm: number | null;
  peak_vorp: number | null;
  peak_mpg: number | null;
  career_win_shares: number | null;
  seasons_played: number;
  games_played: number;
  is_active: boolean;
}

export interface CollegeSeason {
  season: number;
  college_team: string;
  conference: string | null;
  class_year: string | null;
  draft_age: number | null;
  min_pct: number | null;
  usg_pct: number | null;
  ts_pct: number | null;
  ast_pct: number | null;
  to_pct: number | null;
  orb_pct: number | null;
  drb_pct: number | null;
  blk_pct: number | null;
  stl_pct: number | null;
  bpm: number | null;
}

export interface ProspectDetail {
  prospect_id: string;
  player_name: string;
  primary_position: string | null;
  height_inches: number | null;
  draft_pick: DraftInfo | null;
  nba_outcome: CareerOutcome | null;
  college_seasons: CollegeSeason[];
}

export interface TierProbability {
  tier: number;
  tier_label: string;
  probability: number;
}

export interface ShapFactor {
  feature_name: string;
  feature_value: number;
  shap_value: number;
  contribution_sigma: string;
}

export interface PredictionResponse {
  prospect_id: string | null;
  player_name: string;
  projected_tier: number;
  projected_tier_label: string;
  projected_z: number;
  tier_probabilities: TierProbability[];
  top_positive_factors: ShapFactor[];
  top_negative_factors: ShapFactor[];
  model_version: string;
}

export interface PlayerComp {
  prospect_id: string | null;
  player_name: string;
  draft_year: number | null;
  overall_pick: number | null;
  college_team: string;
  similarity_score: number;
  actual_tier: number;
  actual_tier_label: string;
  actual_peak_bpm: number | null;
  actual_peak_mpg: number | null;
}

export interface SimilarityResponse {
  prospect_id: string;
  player_name: string;
  comparisons: PlayerComp[];
}

export interface DraftClassSummary {
  draft_year: number;
  drafted_count: number;
}

export interface DraftClassList {
  classes: DraftClassSummary[];
}

export interface BigBoardItem {
  model_rank: number;
  prospect_id: string;
  player_name: string;
  primary_position: string | null;
  height_inches: number | null;
  latest_team: string;
  conference: string | null;
  draft_age: number | null;
  latest_bpm: number | null;
  ts_pct: number | null;
  overall_pick: number;
  value_delta: number;
  projected_tier: number;
  projected_tier_label: string;
  star_probability: number;
  bust_risk: number;
  projected_z: number;
}

export interface BigBoardResponse {
  draft_year: number;
  total_prospects: number;
  board: BigBoardItem[];
}

export interface SimulatorResponse {
  prediction: PredictionResponse;
  comparisons: PlayerComp[];
}

export interface SimulatorForm {
  primary_position: "G" | "W" | "F" | "C";
  height_inches: number;
  draft_age: number;
  min_pct: number;
  usg_pct: number;
  ts_pct: number;
  fg3a_per_fga: number;
  ast_pct: number;
  to_pct: number;
  orb_pct: number;
  drb_pct: number;
  blk_pct: number;
  stl_pct: number;
  ftr: number;
  ft_pct: number;
  obpm: number;
  dbpm: number;
}

async function errorMessage(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: unknown };
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) {
      const messages = body.detail.map((item) => (item as { msg?: string }).msg).filter(Boolean);
      if (messages.length > 0) return messages.join("; ");
    }
  } catch {
    // fall through to the status code
  }
  return `HTTP ${response.status}`;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(API + path, init);
  if (!response.ok) throw new Error(await errorMessage(response));
  return (await response.json()) as T;
}

export function postJson<T>(path: string, body: unknown, signal?: AbortSignal): Promise<T> {
  return request<T>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
}

/** Fetches `path` and re-runs whenever it changes; `null` skips the request. */
export function useApi<T>(path: string | null): { data: T | null; error: string | null } {
  const [state, setState] = useState<{ data: T | null; error: string | null }>({ data: null, error: null });

  useEffect(() => {
    if (!path) return;
    const controller = new AbortController();
    setState({ data: null, error: null });
    request<T>(path, { signal: controller.signal })
      .then((data) => setState({ data, error: null }))
      .catch((error: unknown) => {
        if ((error as { name?: string }).name === "AbortError") return;
        setState({ data: null, error: error instanceof Error ? error.message : String(error) });
      });
    return () => controller.abort();
  }, [path]);

  return state;
}
