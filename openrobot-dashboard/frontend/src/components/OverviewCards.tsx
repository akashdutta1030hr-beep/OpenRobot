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
      <div className="stat">
        <div className="label">King score</div>
        <div className="value">{fmt(champ?.score ?? data.challenge.king_score)}</div>
        <div className="hint">
          need &gt; {fmt(data.challenge.required_score)} (+{data.challenge.margin})
        </div>
      </div>
      <div className="stat">
        <div className="label">Baseline</div>
        <div className="value">{fmt(baseline)}</div>
        <div className="hint">{data.leaderboard?.baseline?.model_name || "pi0.5"}</div>
      </div>
      <div className="stat">
        <div className="label">Queue</div>
        <div className="value">
          {(qs.done ?? 0) + (qs.failed ?? 0) + (qs.pending ?? 0) + (qs.evaluating ?? 0)}
        </div>
        <div className="hint">
          done {qs.done ?? 0} · failed {qs.failed ?? 0} · reject {data.stats.rejection_total}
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
