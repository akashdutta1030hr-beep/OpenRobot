import type { MinerRow } from "../lib/types";
import { commitmentTime, formatAbsolute, formatRelative } from "../lib/time";

function fmt(n?: number | null, digits = 4) {
  if (n === undefined || n === null || Number.isNaN(n)) return "—";
  return Number(n).toFixed(digits);
}

export type BaseModelInfo = {
  name?: string;
  hf_repo?: string;
  score?: number | null;
};

function hfUrl(repo?: string | null) {
  if (!repo) return null;
  return `https://huggingface.co/${repo}`;
}

export function MinerDetail({
  miner,
  challenge,
  myHotkey,
  baseModel,
  onClose,
  asDrawer = false,
}: {
  miner: MinerRow | null;
  challenge: { margin: number; king_score?: number | null; required_score?: number | null };
  myHotkey: string;
  baseModel?: BaseModelInfo | null;
  onClose?: () => void;
  asDrawer?: boolean;
}) {
  const baseRepo =
    baseModel?.hf_repo || "openroboto-ai/pi05-libero-pytorch";
  const baseName = baseModel?.name || "pi0.5";
  const baseLink = hfUrl(baseRepo);

  if (!miner) {
    return (
      <section className="panel">
        <div className="panel-head">
          <h2>Miner detail</h2>
          {onClose ? (
            <button type="button" className="btn" onClick={onClose}>
              Close
            </button>
          ) : null}
        </div>
        <div className="panel-body empty">Select a miner row.</div>
      </section>
    );
  }

  const isMine = !!myHotkey && miner.hotkey === myHotkey;
  const clearsKing =
    typeof miner.avg_score === "number" &&
    typeof challenge.required_score === "number" &&
    miner.avg_score > challenge.required_score;
  const committed = commitmentTime(miner);
  const deltaVsBase =
    miner.delta_vs_base ??
    (typeof miner.avg_score === "number" && typeof baseModel?.score === "number"
      ? miner.avg_score - baseModel.score
      : null);

  return (
    <section className={`panel detail-panel ${asDrawer ? "drawer-panel" : ""}`}>
      <div className="panel-head">
        <h2>
          {miner.display_name} {isMine ? "· mine" : ""}
        </h2>
        <div className="chip-row">
          <span className={`pill ${miner.status}`}>{miner.status}</span>
          {miner.burn_status ? (
            <span className={`pill burn-${miner.burn_status}`}>burn {miner.burn_status}</span>
          ) : null}
          {onClose ? (
            <button type="button" className="btn" onClick={onClose} aria-label="Close detail">
              ✕ Close
            </button>
          ) : null}
        </div>
      </div>
      <div className="panel-body detail-grid">
        <div className="commit-hero">
          <div className="commit-hero-label">Submission commit time</div>
          <div className="commit-hero-relative">{formatRelative(committed)}</div>
          <div className="commit-hero-absolute mono">{formatAbsolute(committed)}</div>
        </div>

        <div className="base-card">
          <div className="commit-hero-label">Base model (subnet baseline)</div>
          <div className="base-card-title">{baseName}</div>
          <div className="mono base-card-repo">{baseRepo}</div>
          <div className="muted" style={{ marginTop: 6 }}>
            Baseline score:{" "}
            <span className="mono">
              {baseModel?.score == null ? "—" : Number(baseModel.score).toFixed(4)}
            </span>
            {deltaVsBase != null ? (
              <>
                {" "}
                · Δ vs base <span className="mono">{deltaVsBase >= 0 ? "+" : ""}
                {deltaVsBase.toFixed(4)}</span>
              </>
            ) : null}
          </div>
          <div className="chip-row" style={{ marginTop: 12 }}>
            {baseLink ? (
              <a className="btn primary" href={baseLink} target="_blank" rel="noreferrer">
                Open base Hugging Face model
              </a>
            ) : null}
            {miner.hf_url ? (
              <a className="btn" href={miner.hf_url} target="_blank" rel="noreferrer">
                Open miner HF model
              </a>
            ) : null}
          </div>
        </div>

        <div className="timeline">
          <div className="timeline-item">
            <div className="timeline-dot" />
            <div>
              <div className="timeline-title">Committed / announced</div>
              <div className="mono">{formatAbsolute(committed)}</div>
              <div className="muted">{formatRelative(committed)}</div>
            </div>
          </div>
          <div className="timeline-item">
            <div className="timeline-dot" />
            <div>
              <div className="timeline-title">Commit block</div>
              <div className="mono">{miner.commit_block ?? "—"}</div>
              {miner.commit_block_timestamp ? (
                <div className="muted">{formatAbsolute(miner.commit_block_timestamp)}</div>
              ) : null}
            </div>
          </div>
          <div className="timeline-item">
            <div className="timeline-dot" />
            <div>
              <div className="timeline-title">Burn block</div>
              <div className="mono">{miner.burn_block ?? "—"}</div>
              {miner.burn_tx_hash ? (
                <div className="muted mono">{miner.burn_tx_hash.slice(0, 18)}…</div>
              ) : null}
            </div>
          </div>
          <div className="timeline-item">
            <div className="timeline-dot" />
            <div>
              <div className="timeline-title">Eval started</div>
              <div className="mono">{formatAbsolute(miner.eval_started_at)}</div>
              <div className="muted">{formatRelative(miner.eval_started_at)}</div>
            </div>
          </div>
          <div className="timeline-item">
            <div className="timeline-dot" />
            <div>
              <div className="timeline-title">Eval finished</div>
              <div className="mono">{formatAbsolute(miner.eval_finished_at)}</div>
              <div className="muted">
                {formatRelative(miner.eval_finished_at)}
                {miner.eval_duration_sec != null
                  ? ` · took ${Math.round(miner.eval_duration_sec / 60)}m`
                  : ""}
              </div>
            </div>
          </div>
          <div className="timeline-item">
            <div className="timeline-dot" />
            <div>
              <div className="timeline-title">Last updated</div>
              <div className="mono">{formatAbsolute(miner.updated_at)}</div>
              <div className="muted">{formatRelative(miner.updated_at)}</div>
            </div>
          </div>
        </div>

        <div className="chip-row">
          <span className="chip">uid {miner.uid ?? "—"}</span>
          <span className="chip">round {miner.round_num}</span>
          <span className="chip">{miner.success ? "eval success" : "eval failed"}</span>
          <span className="chip">{clearsKing ? "beats king bar" : "below king bar"}</span>
        </div>

        <div className="kv">
          <div className="k">Hotkey</div>
          <div className="mono break-all">{miner.hotkey || "—"}</div>
        </div>
        <div className="kv">
          <div className="k">Coldkey</div>
          <div className="mono break-all">{miner.coldkey || "—"}</div>
        </div>
        <div className="kv">
          <div className="k">Eval / burn</div>
          <div className="mono">
            eval {miner.eval_status || miner.status} · burn {miner.burn_status || "—"}
          </div>
        </div>
        <div className="kv">
          <div className="k">Score</div>
          <div className="mono">
            {fmt(miner.avg_score)}{" "}
            <span className="muted">(need &gt; {fmt(challenge.required_score)})</span>
          </div>
        </div>
        <div className="kv">
          <div className="k">Weight</div>
          <div className="mono">
            {miner.weight == null ? "—" : `${(miner.weight * 100).toFixed(2)}%`}
          </div>
        </div>
        <div className="kv">
          <div className="k">Miner HF</div>
          <div className="break-all">
            {miner.hf_url ? (
              <a className="linkish" href={miner.hf_url} target="_blank" rel="noreferrer">
                {miner.hf_repo}@{miner.hf_commit?.slice(0, 10)}
              </a>
            ) : (
              "—"
            )}
          </div>
        </div>
        <div className="kv">
          <div className="k">Base HF</div>
          <div className="break-all">
            {baseLink ? (
              <a className="linkish" href={baseLink} target="_blank" rel="noreferrer">
                {baseRepo}
              </a>
            ) : (
              baseRepo
            )}
          </div>
        </div>
        <div className="kv">
          <div className="k">Task</div>
          <div className="mono break-all">{miner.task_id}</div>
        </div>
        <div className="kv">
          <div className="k">Seed / drand</div>
          <div className="mono">
            seed {miner.seed ?? "—"} · drand {miner.drand_round ?? "—"}
          </div>
        </div>
        <div className="kv">
          <div className="k">Audit</div>
          <div className="mono break-all">
            {miner.audit?.score_json_url || "—"}
            {miner.audit?.logs_url ? ` · logs ${miner.audit.logs_url}` : " · no remote logs_url"}
          </div>
        </div>
        {miner.reject_reason || miner.eval_error ? (
          <div className="kv">
            <div className="k">Error</div>
            <div style={{ color: "var(--danger)" }}>{miner.reject_reason || miner.eval_error}</div>
          </div>
        ) : null}

        <div>
          <h3 className="section-title">Env scores</h3>
          {miner.env_scores?.length ? (
            <div className="env-bars">
              {miner.env_scores.map((e) => (
                <div className="env-row" key={e.env_name}>
                  <div className="mono muted">{e.env_name.replace("libero_", "")}</div>
                  <div className="bar">
                    <span style={{ width: `${Math.max(0, Math.min(1, e.score)) * 100}%` }} />
                  </div>
                  <div className="mono">{fmt(e.score, 3)}</div>
                </div>
              ))}
            </div>
          ) : (
            <div className="muted">
              No env scores yet.
              {miner.env_list?.length ? ` Suites: ${miner.env_list.join(", ")}` : ""}
            </div>
          )}
        </div>

        <div>
          <h3 className="section-title">Logs</h3>
          <div className="logs">
            {(miner.logs || []).map((log, idx) => (
              <div className={`log ${log.level}`} key={`${log.source}-${idx}`}>
                <strong>[{log.level}]</strong> {log.source}: {log.message}
              </div>
            ))}
          </div>
        </div>

        <div className="btn-stack">
          {baseLink ? (
            <a className="btn primary btn-block" href={baseLink} target="_blank" rel="noreferrer">
              Open base Hugging Face model
            </a>
          ) : null}
          {miner.hf_url || miner.hf_repo_url ? (
            <a
              className="btn btn-block"
              href={miner.hf_url || miner.hf_repo_url || "#"}
              target="_blank"
              rel="noreferrer"
            >
              Open miner Hugging Face model
            </a>
          ) : null}
        </div>
      </div>
    </section>
  );
}
