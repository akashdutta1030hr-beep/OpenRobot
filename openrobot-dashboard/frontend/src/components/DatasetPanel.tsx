import type { DashboardPayload } from "../lib/types";

export function DatasetPanel({ data }: { data: DashboardPayload }) {
  const train = data.dataset?.train || {};
  const val = data.dataset?.val || {};
  const training = data.control.training || {};

  return (
    <section className="panel">
      <div className="panel-head">
        <h2>Round dataset</h2>
        <span className="muted">v{String(data.dataset?.version || data.control.dataset?.version || "—")}</span>
      </div>
      <div className="panel-body detail-grid">
        <div className="kv">
          <div className="k">Train</div>
          <div>
            <div className="mono">
              {String(train.episode_count ?? "—")} episodes · {String(train.unique_instructions ?? "—")} prompts
            </div>
            {typeof train.url === "string" ? (
              <a className="linkish" href={train.url} target="_blank" rel="noreferrer">
                open train.json
              </a>
            ) : null}
            {train.ok === false ? <div style={{ color: "var(--danger)" }}>{String(train.error)}</div> : null}
          </div>
        </div>
        <div className="kv">
          <div className="k">Val</div>
          <div>
            <div className="mono">
              {String(val.episode_count ?? "—")} episodes · {String(val.unique_instructions ?? "—")} prompts
            </div>
            {typeof val.url === "string" ? (
              <a className="linkish" href={val.url} target="_blank" rel="noreferrer">
                open val.json
              </a>
            ) : null}
          </div>
        </div>
        <div className="kv">
          <div className="k">Suites</div>
          <div className="mono">
            {Array.isArray(train.suites) && train.suites.length
              ? train.suites.join(", ")
              : "libero_* (from submissions)"}
          </div>
        </div>
        <div className="kv">
          <div className="k">Training</div>
          <div className="mono">
            lr {String(training.learning_rate ?? "—")} · bs {String(training.batch_size ?? "—")} · lora_r{" "}
            {String(training.lora_r ?? "—")}
          </div>
        </div>
        <div className="muted" style={{ fontSize: "0.82rem", lineHeight: 1.45 }}>
          Round train/val is shared public data. Per-miner “dataset” for scoring is the 6 LIBERO env
          suites shown in the miner detail panel (including swap variants).
        </div>
        {data.benchmark_meta ? (
          <div className="chip-row">
            <span className="chip">{String((data.benchmark_meta as { name?: string }).name || "benchmark")}</span>
            <span className="chip">
              {String(
                ((data.benchmark_meta as { spec?: { suite?: string } }).spec || {}).suite || "LIBERO"
              )}
            </span>
          </div>
        ) : null}
      </div>
    </section>
  );
}
