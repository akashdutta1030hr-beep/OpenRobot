import { useEffect, useMemo, useState } from "react";
import type { DashboardPayload, MinerRow } from "./lib/types";
import { MinerTable } from "./components/MinerTable";
import { MinerDetail } from "./components/MinerDetail";
import { MineIdentity, type MyMinerMeta } from "./components/MineIdentity";
import { OverviewCards } from "./components/OverviewCards";
import { DatasetPanel } from "./components/DatasetPanel";
import { WeightsPanel } from "./components/WeightsPanel";
import { QueueBoard } from "./components/QueueBoard";
import { Segmented, ToggleChip, TopNav, type AppView } from "./components/Nav";

const MY_KEY = "openrobot.myHotkey";
const VIEW_KEY = "openrobot.view";
const DENSITY_KEY = "openrobot.density";
const DEFAULT_HOTKEY = "5GQydi7KcTc8gtHfSAJfrJQ7xKLZPXfdpnEqBRVeJ37DuryX";
const DEFAULT_HF_USER = "joseneto023dev";
const STALE_HOTKEYS = new Set([
  "5Hb34nL1v4vG9a1ahgUJ5j7rgTXTQzKhLm34A4X878g2F2T2",
  "5CZdoxSrx5i9RcHw86fikDFzo48hv5QruHBAB4d6epHaaqxb",
]);

function loadMyHotkey() {
  try {
    return localStorage.getItem(MY_KEY) || DEFAULT_HOTKEY;
  } catch {
    return DEFAULT_HOTKEY;
  }
}

function loadView(): AppView {
  try {
    const v = localStorage.getItem(VIEW_KEY) as AppView | null;
    if (
      v &&
      ["overview", "miners", "weights", "dataset", "queue", "mine", "settings"].includes(v)
    ) {
      return v;
    }
  } catch {
    /* ignore */
  }
  return "overview";
}

function commitmentMs(m: MinerRow): number {
  if (m.submitted_at) {
    const t = Date.parse(m.submitted_at);
    return Number.isNaN(t) ? 0 : t;
  }
  if (typeof m.commit_block_timestamp === "number") {
    return m.commit_block_timestamp > 1e12
      ? m.commit_block_timestamp
      : m.commit_block_timestamp * 1000;
  }
  return 0;
}

export default function App() {
  const [data, setData] = useState<DashboardPayload | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [query, setQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState("all");
  const [sort, setSort] = useState<"time" | "score" | "weight" | "status">("time");
  const [selectedId, setSelectedId] = useState("");
  const [myHotkey, setMyHotkey] = useState(loadMyHotkey);
  const [myDraft, setMyDraft] = useState(loadMyHotkey);
  const [view, setView] = useState<AppView>(loadView);
  const [mineOnly, setMineOnly] = useState(false);
  const [successOnly, setSuccessOnly] = useState(false);
  const [hasWeightOnly, setHasWeightOnly] = useState(false);
  const [autoRefresh, setAutoRefresh] = useState(true);
  const [density, setDensity] = useState<"comfy" | "compact">(() => {
    try {
      return (localStorage.getItem(DENSITY_KEY) as "comfy" | "compact") || "comfy";
    } catch {
      return "comfy";
    }
  });

  async function refresh(force = false) {
    setLoading(true);
    setError("");
    try {
      const res = await fetch(`/api/dashboard${force ? "?force=true" : ""}`);
      if (!res.ok) {
        const body = await res.text();
        throw new Error(body || `HTTP ${res.status}`);
      }
      const json = (await res.json()) as DashboardPayload;
      setData(json);
      // Keep existing selection if still present; otherwise leave closed (no auto-open crush)
      setSelectedId((prev) => {
        if (prev && json.miners.some((m) => m.task_id === prev)) return prev;
        return prev;
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    refresh(true);
  }, []);

  useEffect(() => {
    const pinned = data?.my_miner?.hotkey_ss58;
    if (!pinned) return;
    if (!myHotkey || STALE_HOTKEYS.has(myHotkey)) {
      setMyHotkey(pinned);
      setMyDraft(pinned);
    }
  }, [data?.my_miner?.hotkey_ss58, myHotkey]);

  useEffect(() => {
    if (!myHotkey) return;
    try {
      localStorage.setItem(MY_KEY, myHotkey);
    } catch {
      /* ignore */
    }
  }, [myHotkey]);

  useEffect(() => {
    if (!autoRefresh) return;
    const id = window.setInterval(() => refresh(false), 30000);
    return () => window.clearInterval(id);
  }, [autoRefresh]);

  useEffect(() => {
    try {
      localStorage.setItem(VIEW_KEY, view);
    } catch {
      /* ignore */
    }
  }, [view]);

  useEffect(() => {
    try {
      localStorage.setItem(DENSITY_KEY, density);
    } catch {
      /* ignore */
    }
  }, [density]);

  const selected = useMemo(
    () => data?.miners.find((m) => m.task_id === selectedId) || null,
    [data, selectedId]
  );

  const statusOptions = useMemo(() => {
    if (!data) return [{ id: "all", label: "All", count: 0 }];
    const opts = [
      { id: "all", label: "All", count: data.stats.miner_rows },
      ...Object.keys(data.stats.status_counts)
        .sort()
        .map((s) => ({ id: s, label: s, count: data.stats.status_counts[s] })),
    ];
    return opts;
  }, [data]);

  const filtered = useMemo(() => {
    if (!data) return [] as MinerRow[];
    let rows = [...data.miners];
    const q = query.trim().toLowerCase();
    if (q) {
      rows = rows.filter((m) =>
        [
          m.hotkey,
          m.coldkey,
          m.display_name,
          m.model_name,
          m.hf_repo,
          m.task_id,
          String(m.uid ?? ""),
        ]
          .join(" ")
          .toLowerCase()
          .includes(q)
      );
    }
    if (statusFilter !== "all") rows = rows.filter((m) => m.status === statusFilter);
    if (mineOnly && myHotkey) rows = rows.filter((m) => m.hotkey === myHotkey);
    if (successOnly) rows = rows.filter((m) => m.success);
    if (hasWeightOnly) rows = rows.filter((m) => typeof m.weight === "number" && m.weight > 0);

    rows.sort((a, b) => {
      if (sort === "score") return (b.avg_score ?? -1) - (a.avg_score ?? -1);
      if (sort === "weight") return (b.weight ?? -1) - (a.weight ?? -1);
      if (sort === "time") return commitmentMs(b) - commitmentMs(a);
      return String(a.status).localeCompare(String(b.status));
    });
    if (myHotkey) {
      rows.sort((a, b) => Number(b.hotkey === myHotkey) - Number(a.hotkey === myHotkey));
    }
    return rows;
  }, [data, query, statusFilter, sort, myHotkey, mineOnly, successOnly, hasWeightOnly]);

  function saveMyHotkey() {
    const v = myDraft.trim();
    setMyHotkey(v);
    try {
      localStorage.setItem(MY_KEY, v);
    } catch {
      /* ignore */
    }
  }

  function changeView(next: AppView) {
    setView(next);
    if (next === "mine" && myHotkey && data) {
      const mine = data.miners.find((m) => m.hotkey === myHotkey);
      if (mine) setSelectedId(mine.task_id);
    }
  }

  function openMiner(taskId: string) {
    setSelectedId(taskId);
    setView("miners");
  }

  if (loading && !data) {
    return <div className="loading">Loading OpenRobot Dashboard from live subnet APIs…</div>;
  }

  const mineRow = data?.miners.find((m) => myHotkey && m.hotkey === myHotkey) || null;
  const myMeta: MyMinerMeta | null = data?.my_miner
    ? data.my_miner
    : myHotkey
      ? {
          hotkey_ss58: myHotkey,
          hotkey_tail: myHotkey.slice(-12),
          hf_user: DEFAULT_HF_USER,
          hf_repo_id: `${DEFAULT_HF_USER}/pi05-${myHotkey.slice(-12)}`,
          hf_repo_url: `https://huggingface.co/${DEFAULT_HF_USER}/pi05-${myHotkey.slice(-12)}`,
          model_name: `pi05-${myHotkey.slice(-12)}`,
          hf_user_valid: true,
          protocol_ok: true,
          notes: [
            `HF username ${DEFAULT_HF_USER} is valid.`,
            `Protocol repo must be ${DEFAULT_HF_USER}/pi05-${myHotkey.slice(-12)}.`,
          ],
        }
      : null;

  return (
    <div className={`app density-${density}`}>
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">
            <span className="brand-orb" />
            <h1>OpenRobot</h1>
          </div>
          <p>
            Mining command center for netuid 80 — queue, benchmark, and your pinned miner in one place.
          </p>
        </div>
        <div className="top-actions">
          {data?.round?.champion ? (
            <a
              className="champ-badge"
              href="https://www.openroboto.ai/#/benchmark"
              target="_blank"
              rel="noreferrer"
              title={data.round.champion.model_name || data.round.champion.miner_name || "champion"}
            >
              Champion {Number(data.round.champion.score).toFixed(3)}
              {data.round.status ? ` · ${data.round.status}` : ""}
            </a>
          ) : null}
          <ToggleChip active={autoRefresh} onClick={() => setAutoRefresh((v) => !v)}>
            Auto-refresh {autoRefresh ? "ON" : "OFF"}
          </ToggleChip>
          <a className="btn" href="https://www.openroboto.ai/#/queue" target="_blank" rel="noreferrer">
            Official queue
          </a>
          <a className="btn" href="https://api.openroboto.ai/api/v1/queue/status" target="_blank" rel="noreferrer">
            Live API
          </a>
          <button className="btn primary" onClick={() => refresh(true)} disabled={loading}>
            {loading ? "Refreshing…" : "Refresh"}
          </button>
        </div>
      </header>

      <TopNav
        view={view}
        onChange={changeView}
        counts={{
          miners: data?.stats.miner_rows,
          weights: data?.stats.weights_assigned,
          queue:
            (data?.queue_summary?.pending ?? 0) + (data?.queue_summary?.evaluating ?? 0),
          mine: mineRow ? "★" : "—",
        }}
        right={
          <span className="muted mono" style={{ fontSize: "0.75rem" }}>
            {data ? `synced ${new Date(data.generated_at).toLocaleTimeString()}` : ""}
          </span>
        }
      />

      {error ? <div className="error-banner">{error}</div> : null}

      {data ? (
        <>
          {(view === "overview" || view === "miners" || view === "queue") && <OverviewCards data={data} />}

          {view === "overview" && (
            <div className="overview-grid">
              {myMeta ? (
                <MineIdentity
                  meta={myMeta}
                  miner={mineRow}
                  challenge={data.challenge}
                  onOpenMiners={() => {
                    if (mineRow) openMiner(mineRow.task_id);
                    else changeView("mine");
                  }}
                />
              ) : null}

              <section className="panel">
                <div className="panel-head">
                  <h2>Quick actions</h2>
                </div>
                <div className="panel-body action-grid">
                  <button type="button" className="action-card" onClick={() => changeView("miners")}>
                    <strong>Browse miners</strong>
                    <span className="muted">{data.stats.miner_rows} submissions</span>
                  </button>
                  <button type="button" className="action-card" onClick={() => changeView("queue")}>
                    <strong>Open queue board</strong>
                    <span className="muted">waiting queue · position · ETA</span>
                  </button>
                  <button type="button" className="action-card" onClick={() => changeView("weights")}>
                    <strong>Inspect weights</strong>
                    <span className="muted">{data.stats.weights_assigned} hotkeys</span>
                  </button>
                  <button type="button" className="action-card" onClick={() => changeView("dataset")}>
                    <strong>Round dataset</strong>
                    <span className="muted">v{String(data.dataset?.version || data.control.dataset?.version || "—")}</span>
                  </button>
                  <button type="button" className="action-card" onClick={() => changeView("mine")}>
                    <strong>My miner</strong>
                    <span className="muted mono">
                      {myMeta ? myMeta.hf_repo_id : myHotkey ? "pinned" : "not pinned yet"}
                    </span>
                  </button>
                  <button type="button" className="action-card" onClick={() => changeView("settings")}>
                    <strong>Settings</strong>
                    <span className="muted">density, refresh, hotkey</span>
                  </button>
                </div>
              </section>

              <section className="panel">
                <div className="panel-head">
                  <h2>Challenge target</h2>
                </div>
                <div className="panel-body">
                  <div className="commit-hero">
                    <div className="commit-hero-label">Need to beat king</div>
                    <div className="commit-hero-relative">
                      &gt; {data.challenge.required_score?.toFixed(4) ?? "—"}
                    </div>
                    <div className="commit-hero-absolute mono">
                      king {data.challenge.king_score?.toFixed(4) ?? "—"} + margin{" "}
                      {data.challenge.margin}
                    </div>
                  </div>
                  <div className="chip-row" style={{ marginTop: 12 }}>
                    <button type="button" className="btn" onClick={() => { setStatusFilter("evaluated"); changeView("miners"); }}>
                      Show evaluated
                    </button>
                    <button type="button" className="btn" onClick={() => { setStatusFilter("pending"); changeView("miners"); }}>
                      Show pending
                    </button>
                    <button type="button" className="btn" onClick={() => { setStatusFilter("evaluating"); changeView("miners"); }}>
                      Show evaluating
                    </button>
                    <button type="button" className="btn" onClick={() => { setStatusFilter("eval_failed"); changeView("miners"); }}>
                      Show eval_failed
                    </button>
                    <button type="button" className="btn" onClick={() => { setStatusFilter("rejected"); changeView("miners"); }}>
                      Show rejected
                    </button>
                    <button type="button" className="btn primary" onClick={() => { setSort("score"); changeView("miners"); }}>
                      Sort by score
                    </button>
                  </div>
                </div>
              </section>
            </div>
          )}

          {view === "miners" && (
            <>
              <div className="toolbar">
                <div className="field grow">
                  <label>Search</label>
                  <input
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                    placeholder="hotkey, coldkey, uid, HF repo, model…"
                  />
                </div>
                <Segmented
                  label="Sort"
                  value={sort}
                  onChange={setSort}
                  options={[
                    { id: "time", label: "Time" },
                    { id: "score", label: "Score" },
                    { id: "weight", label: "Weight" },
                    { id: "status", label: "Status" },
                  ]}
                />
              </div>

              <Segmented
                label="Status"
                value={statusFilter}
                onChange={setStatusFilter}
                options={statusOptions.map((o) => ({
                  id: o.id,
                  label: o.label,
                  count: o.count,
                }))}
              />

              <div className="chip-row toolbar-chips">
                <ToggleChip active={mineOnly} onClick={() => setMineOnly((v) => !v)}>
                  Mine only
                </ToggleChip>
                <ToggleChip active={successOnly} onClick={() => setSuccessOnly((v) => !v)}>
                  Success only
                </ToggleChip>
                <ToggleChip active={hasWeightOnly} onClick={() => setHasWeightOnly((v) => !v)}>
                  Has weight
                </ToggleChip>
                <ToggleChip
                  active={density === "compact"}
                  onClick={() => setDensity((d) => (d === "comfy" ? "compact" : "comfy"))}
                >
                  Compact
                </ToggleChip>
                <button
                  type="button"
                  className="btn"
                  onClick={() => {
                    setQuery("");
                    setStatusFilter("all");
                    setMineOnly(false);
                    setSuccessOnly(false);
                    setHasWeightOnly(false);
                    setSort("time");
                  }}
                >
                  Reset filters
                </button>
              </div>

              <div className="miners-full">
                <section className="panel">
                  <div className="panel-head">
                    <h2>
                      Miners <span className="nav-count">{filtered.length}</span>
                    </h2>
                    <div className="chip-row">
                      <button type="button" className="btn" onClick={() => changeView("queue")}>
                        Queue board
                      </button>
                      {selected?.hf_url ? (
                        <a className="btn primary" href={selected.hf_url} target="_blank" rel="noreferrer">
                          Open selected HF
                        </a>
                      ) : null}
                      {selectedId ? (
                        <button type="button" className="btn" onClick={() => setSelectedId("")}>
                          Clear selection
                        </button>
                      ) : null}
                    </div>
                  </div>
                  <div className="panel-body">
                    <MinerTable
                      rows={filtered}
                      selectedId={selectedId}
                      myHotkey={myHotkey}
                      onSelect={setSelectedId}
                    />
                  </div>
                </section>
              </div>

              {selected ? (
                <div className="drawer-root" role="dialog" aria-modal="true">
                  <button
                    type="button"
                    className="drawer-backdrop"
                    aria-label="Close miner detail"
                    onClick={() => setSelectedId("")}
                  />
                  <div className="drawer-sheet">
                    <MinerDetail
                      miner={selected}
                      challenge={data.challenge}
                      myHotkey={myHotkey}
                      asDrawer
                      onClose={() => setSelectedId("")}
                      baseModel={{
                        name:
                          data.round?.base_model?.name ||
                          data.leaderboard?.baseline?.model_name ||
                          "pi0.5",
                        hf_repo:
                          data.round?.base_model?.hf_repo ||
                          data.leaderboard?.baseline?.hf_repo ||
                          "openroboto-ai/pi05-libero-pytorch",
                        score: data.leaderboard?.baseline?.score?.mean ?? null,
                      }}
                    />
                  </div>
                </div>
              ) : null}
            </>
          )}

          {view === "weights" && (
            <div className="single-wide">
              <WeightsPanel weights={data.weights} scores={data.scores} myHotkey={myHotkey} />
              <div className="chip-row" style={{ marginTop: 12 }}>
                <button type="button" className="btn primary" onClick={() => { setHasWeightOnly(true); changeView("miners"); }}>
                  Show weighted miners
                </button>
              </div>
            </div>
          )}

          {view === "dataset" && (
            <div className="single-wide dataset-wide">
              <DatasetPanel data={data} />
              <section className="panel">
                <div className="panel-head">
                  <h2>Training defaults (control.json)</h2>
                </div>
                <div className="panel-body">
                  <pre className="code-block">
                    {JSON.stringify(data.control.training || {}, null, 2)}
                  </pre>
                  <div className="chip-row" style={{ marginTop: 12 }}>
                    {data.control.dataset?.train_url ? (
                      <a className="btn" href={data.control.dataset.train_url} target="_blank" rel="noreferrer">
                        Open train.json
                      </a>
                    ) : null}
                    {data.control.dataset?.val_url ? (
                      <a className="btn" href={data.control.dataset.val_url} target="_blank" rel="noreferrer">
                        Open val.json
                      </a>
                    ) : null}
                  </div>
                </div>
              </section>
            </div>
          )}

          {view === "queue" && (
            <QueueBoard data={data} myHotkey={myHotkey} onOpenMiner={openMiner} />
          )}

          {view === "mine" && (
            <div className="mine-layout">
              {myMeta ? (
                <MineIdentity
                  meta={myMeta}
                  miner={mineRow}
                  challenge={data.challenge}
                  onOpenMiners={() => {
                    if (mineRow) openMiner(mineRow.task_id);
                    else changeView("miners");
                  }}
                />
              ) : null}

              <div className="layout mine-lower">
                <section className="panel">
                  <div className="panel-head">
                    <h2>Pin / identity</h2>
                  </div>
                  <div className="panel-body">
                    <div className="mine-box" style={{ marginBottom: 16 }}>
                      <div className="field" style={{ flex: 1 }}>
                        <label>My miner hotkey (SS58)</label>
                        <input
                          value={myDraft}
                          placeholder="Paste your SS58 hotkey"
                          onChange={(e) => setMyDraft(e.target.value)}
                        />
                      </div>
                      <button className="btn primary" type="button" onClick={saveMyHotkey}>
                        Save pin
                      </button>
                      <button
                        className="btn"
                        type="button"
                        onClick={() => {
                          setMyDraft(DEFAULT_HOTKEY);
                          setMyHotkey(DEFAULT_HOTKEY);
                          try {
                            localStorage.setItem(MY_KEY, DEFAULT_HOTKEY);
                          } catch {
                            /* ignore */
                          }
                        }}
                      >
                        Reset default
                      </button>
                    </div>
                    <div className="chip-row">
                      <ToggleChip active={mineOnly} onClick={() => setMineOnly((v) => !v)}>
                        Filter miners to mine
                      </ToggleChip>
                      <a className="btn" href="http://127.0.0.1:5678" target="_blank" rel="noreferrer">
                        Open local validator
                      </a>
                      <button
                        type="button"
                        className="btn primary"
                        onClick={() => changeView("overview")}
                      >
                        Overview
                      </button>
                    </div>
                  </div>
                </section>
                <aside className="side-stack">
                  {mineRow ? (
                    <MinerDetail
                      miner={mineRow}
                      challenge={data.challenge}
                      myHotkey={myHotkey}
                      baseModel={{
                        name:
                          data.round?.base_model?.name ||
                          data.leaderboard?.baseline?.model_name ||
                          "pi0.5",
                        hf_repo:
                          data.round?.base_model?.hf_repo ||
                          data.leaderboard?.baseline?.hf_repo ||
                          "openroboto-ai/pi05-libero-pytorch",
                        score: data.leaderboard?.baseline?.score?.mean ?? null,
                      }}
                    />
                  ) : (
                    <section className="panel">
                      <div className="panel-head">
                        <h2>On-chain detail</h2>
                      </div>
                      <div className="panel-body empty">
                        Not announced yet. Push to{" "}
                        <span className="mono">{myMeta?.hf_repo_id}</span> then burn+announce.
                      </div>
                    </section>
                  )}
                </aside>
              </div>
            </div>
          )}

          {view === "settings" && (
            <section className="panel">
              <div className="panel-head">
                <h2>Settings</h2>
              </div>
              <div className="panel-body detail-grid">
                <Segmented
                  label="Density"
                  value={density}
                  onChange={setDensity}
                  options={[
                    { id: "comfy", label: "Comfy" },
                    { id: "compact", label: "Compact" },
                  ]}
                />
                <Segmented
                  label="Default landing"
                  value={view}
                  onChange={changeView}
                  options={[
                    { id: "overview", label: "Overview" },
                    { id: "miners", label: "Miners" },
                    { id: "queue", label: "Queue" },
                    { id: "mine", label: "My Miner" },
                  ]}
                />
                <div className="chip-row">
                  <ToggleChip active={autoRefresh} onClick={() => setAutoRefresh((v) => !v)}>
                    Auto-refresh every 30s
                  </ToggleChip>
                </div>
                <div className="mine-box">
                  <div className="field" style={{ flex: 1 }}>
                    <label>Pinned hotkey</label>
                    <input value={myDraft} onChange={(e) => setMyDraft(e.target.value)} />
                  </div>
                  <button className="btn primary" type="button" onClick={saveMyHotkey}>
                    Save
                  </button>
                </div>
                <div className="muted">
                  Upstream: <span className="mono">{data.upstream}</span>
                </div>
              </div>
            </section>
          )}
        </>
      ) : null}
    </div>
  );
}
