import type { MinerRow } from "../lib/types";
import {
  commitmentTime,
  formatAbsolute,
  formatDuration,
  formatRelative,
} from "../lib/time";

function fmt(n?: number | null, digits = 4) {
  if (n === undefined || n === null || Number.isNaN(n)) return "—";
  return Number(n).toFixed(digits);
}

function pctWeight(w?: number | null) {
  if (w === undefined || w === null) return "—";
  return `${(w * 100).toFixed(1)}%`;
}

function TimeCell({
  value,
  sub,
}: {
  value?: string | number | null;
  sub?: string | null;
}) {
  return (
    <div className="time-cell" title={formatAbsolute(value)}>
      <div className="time-relative">{formatRelative(value)}</div>
      <div className="time-absolute mono">{formatAbsolute(value)}</div>
      {sub ? <div className="muted mono">{sub}</div> : null}
    </div>
  );
}

export function MinerTable({
  rows,
  selectedId,
  myHotkey,
  onSelect,
}: {
  rows: MinerRow[];
  selectedId: string;
  myHotkey: string;
  onSelect: (id: string) => void;
}) {
  if (!rows.length) {
    return <div className="empty">No miners match this filter.</div>;
  }

  return (
    <div className="table-wrap">
      <table className="miner-table">
        <thead>
          <tr>
            <th>Miner</th>
            <th>Committed</th>
            <th>Eval start</th>
            <th>Eval finish</th>
            <th>Status</th>
            <th>Score</th>
            <th>Weight</th>
            <th>Model / HF</th>
            <th>Coldkey</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((m, index) => {
            const isMine = !!myHotkey && m.hotkey === myHotkey;
            const when = commitmentTime(m);
            return (
              <tr
                key={m.task_id}
                className={`${selectedId === m.task_id ? "active" : ""} ${isMine ? "mine" : ""}`}
                style={{ animationDelay: `${Math.min(index, 12) * 35}ms` }}
                onClick={() => onSelect(m.task_id)}
              >
                <td>
                  <div className="miner-cell">
                    <div className="miner-avatar" aria-hidden>
                      {(m.display_name || "?").slice(0, 2)}
                    </div>
                    <div>
                      <div className="miner-name">
                        <strong>{m.display_name}</strong>
                        {isMine ? <span className="pill champion">mine</span> : null}
                        {m.board_status === "champion" || m.rank === 1 ? (
                          <span className="pill champion">king</span>
                        ) : null}
                      </div>
                      <div className="muted mono">uid {m.uid ?? "—"} · {m.hotkey.slice(0, 14)}…</div>
                    </div>
                  </div>
                </td>
                <td>
                  <TimeCell
                    value={when}
                    sub={m.commit_block ? `block ${m.commit_block}` : null}
                  />
                </td>
                <td>
                  <TimeCell value={m.eval_started_at} />
                </td>
                <td>
                  <TimeCell
                    value={m.eval_finished_at}
                    sub={
                      m.eval_duration_sec != null
                        ? `took ${formatDuration(m.eval_duration_sec)}`
                        : null
                    }
                  />
                </td>
                <td>
                  <span className={`pill ${m.status}`}>{m.status}</span>
                  <div className="muted status-sub">
                    {m.burn_status ? (
                      <>burn {m.burn_status}</>
                    ) : m.success ||
                      m.status === "evaluated" ||
                      m.status === "done" ||
                      m.status === "champion" ? (
                      "eval ok"
                    ) : (
                      "failed / not ranked"
                    )}
                  </div>
                </td>
                <td className="mono">
                  <div className="score-main">{fmt(m.avg_score)}</div>
                  {m.delta_vs_base != null ? (
                    <div className="muted">Δ {fmt(m.delta_vs_base)}</div>
                  ) : null}
                  {m.rank != null ? <div className="muted">rank {m.rank}</div> : null}
                </td>
                <td className="mono weight-cell">{pctWeight(m.weight)}</td>
                <td>
                  <div className="model-name">{m.model_name || "—"}</div>
                  {m.hf_url ? (
                    <a
                      className="linkish mono"
                      href={m.hf_url}
                      target="_blank"
                      rel="noreferrer"
                      onClick={(e) => e.stopPropagation()}
                    >
                      {m.hf_repo || "Open HF"}
                    </a>
                  ) : (
                    <div className="muted mono">{m.hf_repo || "—"}</div>
                  )}
                </td>
                <td className="mono coldkey-cell" title={m.coldkey || undefined}>
                  {m.coldkey ? (
                    <>
                      <div className="coldkey-main">{m.coldkey.slice(0, 14)}…</div>
                      <div className="muted">{m.coldkey.slice(-12)}</div>
                    </>
                  ) : (
                    "—"
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
