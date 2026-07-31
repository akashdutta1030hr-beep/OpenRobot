import type { DashboardPayload, MinerRow } from "../lib/types";
import { formatAbsolute, formatRelative, commitmentTime } from "../lib/time";

export function QueueBoard({
  data,
  myHotkey,
  onOpenMiner,
}: {
  data: DashboardPayload;
  myHotkey: string;
  onOpenMiner: (taskId: string) => void;
}) {
  const qs = data.queue_summary || {};
  const buckets: { key: string; label: string; rows: MinerRow[] }[] = [
    { key: "done", label: "Done", rows: data.miners.filter((m) => m.status === "done" || m.status === "scored" || m.status === "champion") },
    { key: "failed", label: "Failed", rows: data.miners.filter((m) => m.status === "failed") },
    { key: "rejected", label: "Rejected", rows: data.miners.filter((m) => m.status === "rejected") },
    { key: "pending", label: "Pending / evaluating", rows: data.miners.filter((m) => m.status === "pending" || m.status === "evaluating" || m.status === "unknown") },
  ];

  return (
    <div className="queue-board">
      <div className="chip-row" style={{ marginBottom: 14 }}>
        <span className="chip">pending {qs.pending ?? 0}</span>
        <span className="chip">evaluating {qs.evaluating ?? 0}</span>
        <span className="chip">done {qs.done ?? 0}</span>
        <span className="chip">failed {qs.failed ?? 0}</span>
        <span className="chip">rejections {data.stats.rejection_total}</span>
      </div>

      <div className="queue-columns">
        {buckets.map((b) => (
          <section className="panel queue-col" key={b.key}>
            <div className="panel-head">
              <h2>{b.label}</h2>
              <span className="nav-count">{b.rows.length}</span>
            </div>
            <div className="panel-body queue-list">
              {!b.rows.length ? (
                <div className="empty">Empty</div>
              ) : (
                b.rows.map((m) => (
                  <button
                    key={m.task_id}
                    type="button"
                    className={`queue-card ${myHotkey && m.hotkey === myHotkey ? "mine" : ""}`}
                    onClick={() => onOpenMiner(m.task_id)}
                  >
                    <div className="queue-card-top">
                      <strong>{m.display_name}</strong>
                      <span className={`pill ${m.status}`}>{m.status}</span>
                    </div>
                    <div className="muted mono">{m.hf_repo || "—"}</div>
                    <div className="queue-card-meta">
                      <span>{formatRelative(commitmentTime(m))}</span>
                      <span className="mono">
                        {m.avg_score == null ? "—" : Number(m.avg_score).toFixed(4)}
                      </span>
                    </div>
                    <div className="muted" style={{ fontSize: "0.72rem" }}>
                      {formatAbsolute(commitmentTime(m))}
                    </div>
                  </button>
                ))
              )}
            </div>
          </section>
        ))}
      </div>
    </div>
  );
}
