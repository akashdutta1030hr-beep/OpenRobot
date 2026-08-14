import type { MinerRow } from "../lib/types";

function pct(n?: number | null, digits = 2) {
  if (n === undefined || n === null || Number.isNaN(n)) return "—";
  return `${(Number(n) * 100).toFixed(digits)}%`;
}

function fmt(n?: number | null, digits = 4) {
  if (n === undefined || n === null || Number.isNaN(n)) return "—";
  return Number(n).toFixed(digits);
}

export type MyMinerMeta = {
  hotkey_ss58: string;
  hotkey_tail: string;
  hf_user: string;
  hf_repo_id: string;
  hf_repo_url: string;
  model_name: string;
  legacy_wrong_repo?: string;
  hf_user_valid?: boolean;
  protocol_ok?: boolean;
  local_model_dir?: string;
  notes?: string[];
};

export function MineIdentity({
  meta,
  miner,
  challenge,
  onOpenMiners,
}: {
  meta: MyMinerMeta;
  miner: MinerRow | null;
  challenge: { margin: number; king_score?: number | null; required_score?: number | null };
  onOpenMiners?: () => void;
}) {
  const score = miner?.avg_score ?? null;
  const required = challenge.required_score ?? null;
  const king = challenge.king_score ?? null;
  const clears =
    typeof score === "number" && typeof required === "number" ? score >= required : null;
  const gap =
    typeof score === "number" && typeof required === "number" ? score - required : null;
  const hfUrl = miner?.hf_url || miner?.hf_repo_url || meta.hf_repo_url;
  const repo = miner?.hf_repo || meta.hf_repo_id;
  const modelName = miner?.model_name || meta.model_name;
  const commit = miner?.hf_commit || "";
  const status = miner?.status || "local / not announced";
  const onChain = !!miner && !String(miner.task_id || "").startsWith("local-mine-");

  return (
    <section className="mine-hero panel">
      <div className="mine-hero-glow" aria-hidden="true" />
      <div className="mine-hero-top">
        <div>
          <div className="mine-eyebrow">My miner · OpenRoboto netuid 80</div>
          <h2 className="mine-title">{modelName}</h2>
          <a className="mine-repo mono" href={hfUrl} target="_blank" rel="noreferrer">
            <span className="mine-repo-org">{meta.hf_user}/</span>
            <span className="mine-repo-name">pi05-{meta.hotkey_tail}</span>
          </a>
        </div>
        <div className={`mine-verdict ${clears === true ? "go" : clears === false ? "hold" : "wait"}`}>
          <div className="mine-verdict-label">
            {clears === true ? "CLEARS KING BAR" : clears === false ? "BELOW KING BAR" : "AWAITING SCORE"}
          </div>
          <div className="mine-verdict-score">{score != null ? fmt(score) : "—"}</div>
          <div className="mine-verdict-sub mono">
            need {fmt(required)} · king {fmt(king)} + {challenge.margin}
          </div>
        </div>
      </div>

      <div className="mine-stats">
        <div className="mine-stat">
          <label>Hotkey tail</label>
          <strong className="mono">{meta.hotkey_tail}</strong>
        </div>
        <div className="mine-stat">
          <label>HF user</label>
          <strong className="mono">{meta.hf_user_valid === false ? "invalid" : meta.hf_user}</strong>
        </div>
        <div className="mine-stat">
          <label>Protocol name</label>
          <strong className={meta.protocol_ok ? "ok-text" : "bad-text"}>
            {meta.protocol_ok ? "VALID" : "INVALID"}
          </strong>
        </div>
        <div className="mine-stat">
          <label>On-chain</label>
          <strong>{onChain ? "YES" : "NOT YET"}</strong>
        </div>
        <div className="mine-stat">
          <label>Weight</label>
          <strong>{miner?.weight != null ? pct(miner.weight) : "—"}</strong>
        </div>
        <div className="mine-stat">
          <label>Δ to bar</label>
          <strong className={gap != null && gap >= 0 ? "ok-text" : ""}>
            {gap == null ? "—" : `${gap >= 0 ? "+" : ""}${fmt(gap)}`}
          </strong>
        </div>
      </div>

      <div className="mine-meta-row">
        <span className={`pill ${onChain ? miner?.status || "done" : "pending"}`}>{status}</span>
        {miner?.burn_status ? (
          <span className={`pill burn-${miner.burn_status}`}>burn {miner.burn_status}</span>
        ) : null}
        {commit ? <span className="chip mono">commit {commit.slice(0, 12)}…</span> : (
          <span className="chip warn">protocol repo not pushed yet</span>
        )}
        {meta.legacy_wrong_repo ? (
          <span className="chip warn">legacy {meta.legacy_wrong_repo.split("/").pop()} is invalid</span>
        ) : null}
      </div>
        {commit ? <span className="chip mono">commit {commit.slice(0, 12)}…</span> : (
          <span className="chip warn">protocol repo not pushed yet</span>
        )}
        {meta.legacy_wrong_repo ? (
          <span className="chip warn">legacy {meta.legacy_wrong_repo.split("/").pop()} is invalid</span>
        ) : null}
      </div>

      <div className="mine-actions">
        <a className="btn primary" href={hfUrl} target="_blank" rel="noreferrer">
          Open Hugging Face model
        </a>
        <a
          className="btn"
          href={`https://huggingface.co/${meta.hf_user}`}
          target="_blank"
          rel="noreferrer"
        >
          HF profile
        </a>
        {onOpenMiners ? (
          <button type="button" className="btn" onClick={onOpenMiners}>
            Open in miners
          </button>
        ) : null}
        <a className="btn" href="http://127.0.0.1:5678" target="_blank" rel="noreferrer">
          Local validator
        </a>
      </div>

      {(meta.notes || []).length ? (
        <ul className="mine-notes">
          {meta.notes!.map((n) => (
            <li key={n}>{n}</li>
          ))}
        </ul>
      ) : null}

      <div className="mine-hotkey mono" title={meta.hotkey_ss58}>
        {meta.hotkey_ss58}
      </div>
    </section>
  );
}
