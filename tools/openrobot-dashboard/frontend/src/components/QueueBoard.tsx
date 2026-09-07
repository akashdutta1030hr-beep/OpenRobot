import type { DashboardPayload, MinerRow } from "../lib/types";
import { formatAbsolute, formatRelative, commitmentTime } from "../lib/time";

function fmtEta(minutes?: number | null) {
  if (minutes == null || Number.isNaN(Number(minutes))) return "—";
  const m = Number(minutes);
  if (m < 60) return `~${Math.round(m)}m`;
  const h = Math.floor(m / 60);
  const rem = Math.round(m % 60);
  return rem ? `~${h}h ${rem}m` : `~${h}h`;
}

function shortCommit(c?: string) {
  if (!c) return "—";
  return c.length > 10 ? `${c.slice(0, 7)}…` : c;
}

function sortPending(a: MinerRow, b: MinerRow) {
  const pa = a.queue_position ?? 9999;
  const pb = b.queue_position ?? 9999;
  if (pa !== pb) return pa - pb;
  return (commitmentTime(b) || 0) - (commitmentTime(a) || 0);
}

function sortRecent(a: MinerRow, b: MinerRow) {
  return (commitmentTime(b) || 0) - (commitmentTime(a) || 0);
}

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
  const pending = data.miners
    .filter((m) => m.status === "pending" || m.status === "unknown")
    .sort(sortPending);
  const evaluating = data.miners
    .filter((m) => m.status === "evaluating")
    .sort(sortPending);
  const evaluated = data.miners
    .filter((m) => m.status === "evaluated" || m.status === "done" || m.status === "scored" || m.status === "champion")
    .sort(sortRecent);
  const superseded = data.miners.filter((m) => m.status === "superseded").sort(sortRecent);
  const failed = data.miners
    .filter((m) => m.status === "failed" || m.status === "eval_failed")
    .sort(sortRecent);
  const rejected = data.miners.filter((m) => m.status === "rejected").sort(sortRecent);
  const local = data.miners.filter((m) => m.status === "local");

  const buckets: { key: string; label: string; hint: string; rows: MinerRow[] }[] = [
    {
      key: "pending",
      label: "Pending",
      hint: "Official eval_status=pending — waiting for a worker",
      rows: pending,
    },
    {
      key: "evaluating",
      label: "Evaluating",
      hint: "Official eval_status=evaluating — GPU worker running",
      rows: evaluating,
    },
    {
      key: "evaluated",
      label: "Completed",
      hint: "Official eval_status=evaluated (scored / champion)",
      rows: evaluated,
    },
    {
      key: "superseded",
      label: "Superseded",
      hint: "Older successful submission replaced by a newer one from the same miner",
      rows: superseded,
    },
    {
      key: "failed",
      label: "Failed",
      hint: "Official eval_status=eval_failed",
      rows: failed,
    },
    {
      key: "rejected",
      label: "Rejected",
      hint: "Official eval_status=rejected (payment / format / naming)",
      rows: rejected,
    },
  ];

  if (local.length) {
    buckets.unshift({
      key: "local",
      label: "Local (not submitted)",
      hint: "Pinned miner identity — not on-chain yet",
      rows: local,
    });
  }

  return (
    <div className="queue-board">
      <div className="queue-hero">
        <div>
          <h2 className="queue-title">Evaluation queue</h2>
          <p className="muted">
            Mirrors{" "}
            <a href="https://www.openroboto.ai/#/queue" target="_blank" rel="noreferrer">
              openroboto.ai/#/queue
            </a>{" "}
            — pending → evaluating → evaluated / failed / rejected.
          </p>
        </div>
        <div className="chip-row">
          <span className="chip accent">in queue {qs.pending ?? pending.filter((m) => m.status === "pending").length}</span>
          <span className="chip">evaluating {qs.evaluating ?? evaluating.length}</span>
          <span className="chip ok">
            completed {qs.evaluated ?? qs.done ?? evaluated.length}
          </span>
          <span className="chip">
            superseded {qs.superseded ?? superseded.length}
          </span>
          <span className="chip danger">
            failed {qs.eval_failed ?? qs.failed ?? failed.length}
          </span>
          <span className="chip danger">rejected {qs.rejected ?? rejected.length}</span>
          <span className="chip">total {qs.total ?? data.miners.length}</span>
        </div>
      </div>

      <div className="queue-columns queue-columns-v2">
        {buckets.map((b) => (
          <section className="panel queue-col" key={b.key}>
            <div className="panel-head">
              <div>
                <h2>{b.label}</h2>
                <div className="muted" style={{ fontSize: "0.72rem", marginTop: 4 }}>
                  {b.hint}
                </div>
              </div>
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
                      <strong>
                        {m.queue_position != null ? (
                          <span className="queue-pos">#{m.queue_position}</span>
                        ) : null}
                        {m.display_name}
                        {m.uid != null ? <span className="muted"> · uid {m.uid}</span> : null}
                      </strong>
                      <span className={`pill ${m.status}`}>{m.status}</span>
                    </div>
                    <div className="muted mono queue-repo">{m.hf_repo || "—"}</div>
                    <div className="queue-card-meta">
                      <span>{formatRelative(commitmentTime(m))}</span>
                      {m.status === "pending" || m.status === "evaluating" ? (
                        <span className="mono">ETA {fmtEta(m.evaltime_min)}</span>
                      ) : (
                        <span className="mono">
                          {m.avg_score == null ? "—" : Number(m.avg_score).toFixed(4)}
                        </span>
                      )}
                    </div>
                    <div className="queue-card-foot muted">
                      <span>{formatAbsolute(commitmentTime(m))}</span>
                      <span className="mono">
                        {shortCommit(m.hf_commit)}
                        {m.burn_status ? ` · burn ${m.burn_status}` : ""}
                      </span>
                    </div>
                    {m.reject_reason ? (
                      <div className="queue-reject">{m.reject_reason}</div>
                    ) : null}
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
