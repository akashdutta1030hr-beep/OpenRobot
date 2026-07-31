import { useEffect, useMemo, useState } from "react";
import type { DashboardPayload, MinerRow } from "./lib/types";
import { MinerTable } from "./components/MinerTable";
import { MinerDetail } from "./components/MinerDetail";
import { OverviewCards } from "./components/OverviewCards";
import { DatasetPanel } from "./components/DatasetPanel";
import { WeightsPanel } from "./components/WeightsPanel";

const MY_KEY = "openrobot.myHotkey";

function loadMyHotkey() {
  try {
    return localStorage.getItem(MY_KEY) || "";
  } catch {
    return "";
  }
}

export default function App() {
  const [data, setData] = useState<DashboardPayload | null>(null);
  const [error, setError] = useState<string>("");
  const [loading, setLoading] = useState(true);
  const [query, setQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState("all");
  const [sort, setSort] = useState("time");
  const [selectedId, setSelectedId] = useState<string>("");
  const [myHotkey, setMyHotkey] = useState(loadMyHotkey);
  const [myDraft, setMyDraft] = useState(loadMyHotkey);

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
      if (!selectedId && json.miners[0]) {
        setSelectedId(json.miners[0].task_id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    refresh(true);
    const id = window.setInterval(() => refresh(false), 30000);
    return () => window.clearInterval(id);
  }, []);

  const selected = useMemo(
    () => data?.miners.find((m) => m.task_id === selectedId) || null,
    [data, selectedId]
  );

  const filtered = useMemo(() => {
    if (!data) return [] as MinerRow[];
    let rows = [...data.miners];
    const q = query.trim().toLowerCase();
    if (q) {
      rows = rows.filter((m) =>
        [m.hotkey, m.display_name, m.model_name, m.hf_repo, m.task_id, String(m.uid ?? "")]
          .join(" ")
          .toLowerCase()
          .includes(q)
      );
    }
    if (statusFilter !== "all") {
      rows = rows.filter((m) => m.status === statusFilter);
    }
    rows.sort((a, b) => {
      if (sort === "score") {
        return (b.avg_score ?? -1) - (a.avg_score ?? -1);
      }
      if (sort === "weight") {
        return (b.weight ?? -1) - (a.weight ?? -1);
      }
      if (sort === "time") {
        const ms = (m: MinerRow) => {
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
        };
        return ms(b) - ms(a);
      }
      return String(a.status).localeCompare(String(b.status));
    });
    // Pin my miner to top when present
    if (myHotkey) {
      rows.sort((a, b) => Number(b.hotkey === myHotkey) - Number(a.hotkey === myHotkey));
    }
    return rows;
  }, [data, query, statusFilter, sort, myHotkey]);

  function saveMyHotkey() {
    const v = myDraft.trim();
    setMyHotkey(v);
    try {
      localStorage.setItem(MY_KEY, v);
    } catch {
      /* ignore */
    }
  }

  if (loading && !data) {
    return <div className="loading">Loading OpenRobot Dashboard from live subnet APIs…</div>;
  }

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">
            <span className="brand-orb" />
            <h1>OpenRobot Dashboard</h1>
          </div>
          <p>
            Local mining command center for OpenRoboto netuid 80 — live submissions, scores,
            weights, audit trails, HF models, and round datasets.
          </p>
        </div>
        <div className="top-actions">
          <a className="btn" href="https://www.openroboto.ai/#/benchmark" target="_blank" rel="noreferrer">
            Official benchmark
          </a>
          <button className="btn primary" onClick={() => refresh(true)} disabled={loading}>
            {loading ? "Refreshing…" : "Refresh now"}
          </button>
        </div>
      </header>

      {error ? <div className="error-banner">{error}</div> : null}

      {data ? (
        <>
          <OverviewCards data={data} />

          <div className="mine-box">
            <div className="field">
              <label>Pin my miner hotkey</label>
              <input
                value={myDraft}
                placeholder="5CFaVXR8jDBAJtoawKJ24Jnx1BUiGDgvhf1hcBV2ZV9oLbXs"
                onChange={(e) => setMyDraft(e.target.value)}
              />
            </div>
            <button className="btn primary" onClick={saveMyHotkey}>
              Save
            </button>
          </div>

          <div className="layout">
            <section className="panel">
              <div className="panel-head">
                <h2>All miner submissions ({filtered.length})</h2>
                <span className="muted mono">
                  updated {new Date(data.generated_at).toLocaleString()}
                </span>
              </div>
              <div className="panel-body">
                <div className="filters">
                  <div className="field">
                    <label>Search</label>
                    <input
                      value={query}
                      onChange={(e) => setQuery(e.target.value)}
                      placeholder="hotkey, uid, HF repo, model…"
                    />
                  </div>
                  <div className="field">
                    <label>Status</label>
                    <select value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)}>
                      <option value="all">All</option>
                      {Object.keys(data.stats.status_counts)
                        .sort()
                        .map((s) => (
                          <option key={s} value={s}>
                            {s} ({data.stats.status_counts[s]})
                          </option>
                        ))}
                    </select>
                  </div>
                  <div className="field">
                    <label>Sort</label>
                    <select value={sort} onChange={(e) => setSort(e.target.value)}>
                      <option value="time">Commit time</option>
                      <option value="score">Score</option>
                      <option value="weight">Weight</option>
                      <option value="status">Status</option>
                    </select>
                  </div>
                </div>

                <MinerTable
                  rows={filtered}
                  selectedId={selectedId}
                  myHotkey={myHotkey}
                  onSelect={setSelectedId}
                />
              </div>
            </section>

            <aside className="side-stack">
              <MinerDetail miner={selected} challenge={data.challenge} myHotkey={myHotkey} />
              <WeightsPanel weights={data.weights} scores={data.scores} myHotkey={myHotkey} />
              <DatasetPanel data={data} />
            </aside>
          </div>
        </>
      ) : null}
    </div>
  );
}
