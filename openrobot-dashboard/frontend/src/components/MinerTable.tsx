import type { MinerRow } from "../lib/types";
import { commitmentTime, formatAbsolute, formatRelative } from "../lib/time";

function fmt(n?: number | null, digits = 4) {
  if (n === undefined || n === null || Number.isNaN(n)) return "—";
  return Number(n).toFixed(digits);
}

function pctWeight(w?: number | null) {
  if (w === undefined || w === null) return "—";
  return `${(w * 100).toFixed(1)}%`;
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
            <th>Status</th>
            <th>Score</th>
            <th>Weight</th>
            <th>Model / HF</th>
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
                  <div className="time-cell" title={formatAbsolute(when)}>
                    <div className="time-relative">{formatRelative(when)}</div>
                    <div className="time-absolute mono">{formatAbsolute(when)}</div>
                    {m.commit_block ? (
                      <div className="muted mono">block {m.commit_block}</div>
                    ) : null}
                  </div>
                </td>
                <td>
                  <span className={`pill ${m.status}`}>{m.status}</span>
                  <div className="muted status-sub">
                    {m.success ? "eval ok" : "failed / not ranked"}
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
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
