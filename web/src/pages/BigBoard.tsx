import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import type { BigBoardResponse, DraftClassList } from "../api";
import { useApi } from "../api";
import { ErrorBox, Loading, TierPill, fixed, formatHeight, pct } from "../components";

type SortKey =
  | "model_rank"
  | "player_name"
  | "primary_position"
  | "height_inches"
  | "draft_age"
  | "latest_bpm"
  | "ts_pct"
  | "overall_pick"
  | "value_delta"
  | "projected_tier"
  | "star_probability";

type Sort = { key: SortKey; dir: number };

const POSITION_ORDER: Record<string, number> = { G: 0, W: 1, F: 2, C: 3 };

function Head(props: {
  label: string;
  sortKey: SortKey;
  sort: Sort;
  onSort: (key: SortKey) => void;
}) {
  const active = props.sort.key === props.sortKey;
  const ariaSort: "ascending" | "descending" | "none" = active
    ? props.sort.dir === 1
      ? "ascending"
      : "descending"
    : "none";
  return (
    <th scope="col" aria-sort={ariaSort} className="whitespace-nowrap px-3 py-2 font-medium">
      <button
        type="button"
        onClick={() => props.onSort(props.sortKey)}
        className={`inline-flex w-full items-center gap-1 ${
          active ? "text-zinc-800" : "text-zinc-500 hover:text-zinc-800"
        }`}
      >
        {props.label}
        <span aria-hidden="true" className={`text-[9px] leading-none ${active ? "" : "opacity-0"}`}>
          {props.sort.dir === -1 ? "▼" : "▲"}
        </span>
      </button>
    </th>
  );
}

export default function BigBoard() {
  const classes = useApi<DraftClassList>("/api/v1/draft-classes");
  const [year, setYear] = useState<number | null>(null);
  const [sort, setSort] = useState<Sort>({ key: "model_rank", dir: 1 });

  useEffect(() => {
    if (year === null && classes.data && classes.data.classes.length > 0) {
      setYear(classes.data.classes[0].draft_year);
    }
  }, [classes.data, year]);

  const board = useApi<BigBoardResponse>(year === null ? null : `/api/v1/draft-classes/${year}/big-board?limit=60`);

  const rows = useMemo(() => {
    const source = board.data?.board ?? [];
    return [...source].sort((a, b) => {
      const left = a[sort.key];
      const right = b[sort.key];

      if (left === null || right === null) {
        if (left === right) return a.model_rank - b.model_rank;
        return left === null ? 1 : -1;
      }

      let primary: number;
      if (sort.key === "primary_position") {
        primary = (POSITION_ORDER[left as string] ?? 99) - (POSITION_ORDER[right as string] ?? 99);
      } else if (typeof left === "number" && typeof right === "number") {
        primary = left - right;
      } else {
        primary = String(left).localeCompare(String(right));
      }

      return primary === 0 ? a.model_rank - b.model_rank : primary * sort.dir;
    });
  }, [board.data, sort]);

  const onSort = (key: SortKey) =>
    setSort((current) => (current.key === key ? { key, dir: -current.dir } : { key, dir: 1 }));

  return (
    <div className="max-w-5xl space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Big board</h1>
          <p className="mt-1 text-sm text-zinc-500">
            Every drafted collegiate player in a class, ranked by the model&apos;s projected career z-score.
          </p>
        </div>
        <label className="flex items-center gap-2 text-sm text-zinc-600">
          Draft class:
          <select
            value={year ?? ""}
            onChange={(event) => setYear(Number(event.target.value))}
            disabled={!classes.data}
            className="rounded-md border border-zinc-300 bg-white px-2 py-1.5 text-sm text-zinc-900"
          >
            {classes.data?.classes.map((entry) => (
              <option key={entry.draft_year} value={entry.draft_year}>
                {entry.draft_year}
              </option>
            ))}
          </select>
        </label>
      </header>

      {classes.error && <ErrorBox message={classes.error} />}
      {board.error && <ErrorBox message={board.error} />}
      {!classes.error && !board.error && !board.data && <Loading label="Loading board" />}

      {board.data && (
        <div className="overflow-hidden rounded-xl border border-zinc-200 bg-white">
          <div className="w-full overflow-x-auto">
            <table className="w-full table-fixed text-sm">
              <colgroup>
                <col className="w-10" />
                <col className="w-48" />
                <col className="w-24" />
                <col className="w-20" />
                <col className="w-16" />
                <col className="w-16" />
                <col className="w-16" />
                <col className="w-16" />
                <col className="w-12" />
                <col className="w-44" />
                <col className="w-24" />
              </colgroup>
              <thead>
                <tr className="border-b border-zinc-200 bg-zinc-50 text-left text-xs uppercase tracking-wide">
                  <Head label="#" sortKey="model_rank" sort={sort} onSort={onSort} />
                  <Head label="Prospect" sortKey="player_name" sort={sort} onSort={onSort} />
                  <Head label="Position" sortKey="primary_position" sort={sort} onSort={onSort} />
                  <Head label="Height" sortKey="height_inches" sort={sort} onSort={onSort} />
                  <Head label="Age" sortKey="draft_age" sort={sort} onSort={onSort} />
                  <Head label="BPM" sortKey="latest_bpm" sort={sort} onSort={onSort} />
                  <Head label="TS%" sortKey="ts_pct" sort={sort} onSort={onSort} />
                  <Head label="Pick" sortKey="overall_pick" sort={sort} onSort={onSort} />
                  <Head label="Δ" sortKey="value_delta" sort={sort} onSort={onSort} />
                  <Head label="Tier" sortKey="projected_tier" sort={sort} onSort={onSort} />
                  <Head label="Star" sortKey="star_probability" sort={sort} onSort={onSort} />
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-100">
                {rows.map((row) => (
                  <tr key={row.prospect_id} className="hover:bg-zinc-50">
                    <td className="px-3 py-2 tabular-nums text-zinc-500">{row.model_rank}</td>
                    <td className="px-3 py-2">
                      <Link
                        to={`/prospects/${row.prospect_id}`}
                        className="font-medium text-zinc-900 hover:text-emerald-700"
                      >
                        {row.player_name}
                      </Link>
                      <p className="text-xs text-zinc-500">{row.latest_team}</p>
                    </td>
                    <td className="px-3 py-2 text-zinc-600">{row.primary_position ?? "—"}</td>
                    <td className="px-3 py-2 tabular-nums text-zinc-600">{formatHeight(row.height_inches)}</td>
                    <td className="px-3 py-2 tabular-nums text-zinc-600">{fixed(row.draft_age)}</td>
                    <td className="px-3 py-2 tabular-nums text-zinc-600">{fixed(row.latest_bpm)}</td>
                    <td className="px-3 py-2 tabular-nums text-zinc-600">{pct(row.ts_pct)}</td>
                    <td className="px-3 py-2 tabular-nums text-zinc-600">{row.overall_pick}</td>
                    <td
                      className={`px-3 py-2 tabular-nums ${
                        row.value_delta > 0
                          ? "text-emerald-600"
                          : row.value_delta < 0
                            ? "text-rose-600"
                            : "text-zinc-400"
                      }`}
                    >
                      {row.value_delta > 0 ? `+${row.value_delta}` : row.value_delta}
                    </td>
                    <td className="px-3 py-2">
                      <TierPill tier={row.projected_tier} label={row.projected_tier_label} />
                    </td>
                    <td className="px-3 py-2">
                      <div className="flex items-center gap-2">
                        <div className="h-1.5 w-8 shrink-0 overflow-hidden rounded-full bg-zinc-100">
                          <div
                            className="h-full rounded-full bg-emerald-500"
                            style={{ width: `${row.star_probability * 100}%` }}
                          />
                        </div>
                        <span className="text-xs tabular-nums text-zinc-600">
                          {(row.star_probability * 100).toFixed(0)}%
                        </span>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
