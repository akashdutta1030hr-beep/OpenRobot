import type { DashboardPayload } from "../lib/types";

function fmt(n?: number | null, digits = 4) {
  if (n === undefined || n === null || Number.isNaN(n)) return "—";
  return n.toFixed(digits);
}

export function OverviewCards({ data }: { data: DashboardPayload }) {
  const round = data.round;
  const champ = round?.champion;
  const baseline = data.leaderboard?.baseline?.score?.mean;
  const qs = data.queue_summary || {};
  const waiting = (qs.pending ?? 0) + (qs.evaluating ?? 0);
  const evaluated = qs.evaluated ?? qs.done ?? 0;
  const failed = qs.eval_failed ?? qs.failed ?? 0;

  return (
    <div className="stats">
      <div className="stat">
        <div className="label">Round</div>
        <div className="value">{round?.label || `R${data.control.round}`}</div>
        <div className="hint">
          {round?.status || data.control.status} · {round?.network || "finney"}
        </div>
      </div>
      <div className="stat">
        <div className="label">Submissions</div>
        <div className="value">{data.stats.miner_rows}</div>
        <div className="hint">
          reported {data.stats.submission_count_reported ?? "—"} · unique{" "}
          {data.stats.unique_hotkeys}
        </div>
      </div>
      <div className="stat accent-stat">
        <div className="label">Champion</div>
        <div className="value">{fmt(champ?.score ?? data.challenge.king_score, 3)}</div>
        <div className="hint">
          {champ?.model_name || champ?.miner_name || "—"} · need &gt;{" "}
          {fmt(data.challenge.required_score, 3)}
        </div>
      </div>
      <div className="stat">
        <div className="label">Baseline</div>
        <div className="value">{fmt(baseline)}</div>
        <div className="hint">{data.leaderboard?.baseline?.model_name || "pi0.5"}</div>
      </div>
      <div className="stat">
        <div className="label">Queue</div>
        <div className="value">{waiting}</div>
        <div className="hint">
          waiting · evaluated {evaluated} · failed {failed} · reject{" "}
          {qs.rejected ?? data.stats.rejection_total}
        </div>
      </div>
      <div className="stat">
        <div className="label">Burn fee</div>
        <div className="value">{data.control.payment?.burn_rate_tao ?? "—"}</div>
        <div className="hint">TAO · weights {data.stats.weights_assigned}</div>
      </div>
    </div>
  );
}
