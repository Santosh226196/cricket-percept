"use client";

import { useState } from "react";

import { PlayerComparison } from "@/components/PlayerComparison";
import {
  Button,
  Card,
  Caveat,
  EmptyState,
  ErrorState,
  Metric,
  SectionHeading,
  Spinner,
  Table,
} from "@/components/ui";
import { api } from "@/lib/api";
import { formatPercent, titleCase } from "@/lib/format";
import { useAsync } from "@/lib/hooks";
import type { Player } from "@/lib/types";

export default function PlayersPage() {
  const players = useAsync(() => api.listPlayers(), []);
  const [selected, setSelected] = useState<Player | null>(null);

  return (
    <div className="space-y-6">
      <SectionHeading
        title="Players"
        description="Name the people in your footage and link them to tracks, so statistics accumulate across videos instead of resetting every upload."
      />

      <div className="grid gap-6 lg:grid-cols-[1.4fr,1fr]">
        <Card title="Registered players">
          {players.loading ? (
            <Spinner />
          ) : players.error ? (
            <ErrorState message={players.error} onRetry={players.reload} />
          ) : (players.data ?? []).length === 0 ? (
            <EmptyState
              title="No players registered"
              reason="Add a player, then link them to a track from a video's Player tracking tab."
            />
          ) : (
            <Table head={["Name", "Role", "Handedness", "Team", ""]}>
              {players.data!.map((player) => (
                <tr key={player.id} className="hover:bg-ground-soft/40">
                  <td className="px-3 py-2 font-medium text-slate-200">{player.name}</td>
                  <td className="px-3 py-2 text-slate-400">
                    {player.role ? titleCase(player.role) : "—"}
                  </td>
                  <td className="px-3 py-2 text-slate-400">{titleCase(player.handedness)}</td>
                  <td className="px-3 py-2 text-slate-400">{player.team || "—"}</td>
                  <td className="px-3 py-2 text-right">
                    <Button variant="ghost" onClick={() => setSelected(player)}>
                      Statistics
                    </Button>
                  </td>
                </tr>
              ))}
            </Table>
          )}
        </Card>

        <AddPlayer onCreated={players.reload} />
      </div>

      {selected && <PlayerStatistics player={selected} />}

      <PlayerComparison />
    </div>
  );
}

function AddPlayer({ onCreated }: { onCreated: () => void }) {
  const [name, setName] = useState("");
  const [role, setRole] = useState("");
  const [team, setTeam] = useState("");
  const [handedness, setHandedness] = useState("unknown");
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const submit = async () => {
    if (!name.trim()) return;
    setSaving(true);
    setError(null);
    try {
      await api.createPlayer({ name: name.trim(), role, team, handedness });
      setName("");
      setRole("");
      setTeam("");
      onCreated();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  return (
    <Card title="Add a player">
      <form
        className="space-y-3"
        onSubmit={(event) => {
          event.preventDefault();
          void submit();
        }}
      >
        <Field label="Name" value={name} onChange={setName} placeholder="A. Player" required />
        <label className="block">
          <span className="mb-1 block text-xs font-medium text-slate-400">Role</span>
          <select
            value={role}
            onChange={(event) => setRole(event.target.value)}
            className="w-full rounded-lg border border-ground-line bg-ground-soft px-3 py-2 text-sm text-slate-200"
          >
            <option value="">—</option>
            {["batsman", "bowler", "fielder", "wicket_keeper", "umpire"].map((value) => (
              <option key={value} value={value}>
                {titleCase(value)}
              </option>
            ))}
          </select>
        </label>
        <label className="block">
          <span className="mb-1 block text-xs font-medium text-slate-400">Handedness</span>
          <select
            value={handedness}
            onChange={(event) => setHandedness(event.target.value)}
            className="w-full rounded-lg border border-ground-line bg-ground-soft px-3 py-2 text-sm text-slate-200"
          >
            {["unknown", "right", "left"].map((value) => (
              <option key={value} value={value}>
                {titleCase(value)}
              </option>
            ))}
          </select>
        </label>
        <Field label="Team" value={team} onChange={setTeam} placeholder="Optional" />

        {error && <Caveat tone="warn">{error}</Caveat>}

        <Button type="submit" disabled={saving || !name.trim()} className="w-full">
          {saving ? "Saving…" : "Add player"}
        </Button>
      </form>

      <Caveat>
        Linking a track to a player is a manual step by design. Matching people across videos
        automatically would mean person re-identification, which this project avoids on the
        privacy grounds set out in spec section 58.
      </Caveat>
    </Card>
  );
}

function Field({
  label,
  value,
  onChange,
  placeholder,
  required,
}: {
  label: string;
  value: string;
  onChange: (value: string) => void;
  placeholder?: string;
  required?: boolean;
}) {
  return (
    <label className="block">
      <span className="mb-1 block text-xs font-medium text-slate-400">{label}</span>
      <input
        value={value}
        required={required}
        placeholder={placeholder}
        onChange={(event) => onChange(event.target.value)}
        className="w-full rounded-lg border border-ground-line bg-ground-soft px-3 py-2 text-sm text-slate-200 placeholder:text-slate-600"
      />
    </label>
  );
}

function PlayerStatistics({ player }: { player: Player }) {
  const { data, error, loading, reload } = useAsync(
    () => api.playerStatistics(player.id),
    [player.id],
  );

  if (loading) return <Spinner />;
  if (error) return <ErrorState message={error} onRetry={reload} />;
  if (!data) return null;

  const aggregate = data.aggregate ?? {};

  return (
    <Card title={`${player.name} — statistics`} subtitle="Aggregated across every linked video">
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Metric label="Videos" value={data.videos_analysed} />
        <Metric label="Balls faced" value={data.balls_faced} />
        <Metric label="Shots classified" value={data.shots_classified} />
        <Metric
          label="Strike rate"
          value={aggregate.strike_rate}
          unavailable={
            aggregate.strike_rate === null || aggregate.strike_rate === undefined
              ? "Needs ball-by-ball run data"
              : undefined
          }
        />
        <Metric
          label="Technique score"
          value={aggregate.mean_technique_score}
          tone="estimate"
          unavailable={
            aggregate.mean_technique_score === null ||
            aggregate.mean_technique_score === undefined
              ? "No usable pose data yet"
              : undefined
          }
          hint="Unvalidated prototype heuristic"
        />
        <Metric
          label="Distance covered"
          value={
            aggregate.total_distance !== undefined
              ? `${aggregate.total_distance} ${aggregate.distance_unit ?? "px"}`
              : null
          }
          tone={aggregate.distance_calibrated ? "default" : "estimate"}
          unavailable={aggregate.total_distance === undefined ? "No linked tracks" : undefined}
        />
      </div>

      {Object.keys(data.shot_distribution).length > 0 && (
        <div className="mt-4">
          <p className="mb-2 text-xs font-medium uppercase tracking-wide text-slate-400">
            Shot distribution
          </p>
          <div className="space-y-1.5">
            {Object.entries(data.shot_distribution).map(([shot, share]) => (
              <div key={shot} className="flex items-center gap-3">
                <span className="w-32 shrink-0 text-xs text-slate-300">{shot}</span>
                <div className="h-2 flex-1 overflow-hidden rounded-full bg-ground-line">
                  <div className="h-full rounded-full bg-pitch" style={{ width: `${share}%` }} />
                </div>
                <span className="w-12 text-right text-xs tabular-nums text-slate-400">
                  {formatPercent(share)}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {data.note && <Caveat>{data.note}</Caveat>}
    </Card>
  );
}
