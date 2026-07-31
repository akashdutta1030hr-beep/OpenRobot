export function WeightsPanel({
  weights,
  scores,
  myHotkey,
}: {
  weights: Record<string, number>;
  scores: Record<string, number>;
  myHotkey: string;
}) {
  const rows = Object.entries(weights)
    .map(([hotkey, weight]) => ({
      hotkey,
      weight,
      score: scores[hotkey],
    }))
    .sort((a, b) => b.weight - a.weight);

  return (
    <section className="panel">
      <div className="panel-head">
        <h2>On-chain weight map</h2>
        <span className="muted">{rows.length} hotkeys</span>
      </div>
      <div className="panel-body">
        {!rows.length ? (
          <div className="empty">No weights published.</div>
        ) : (
          <div className="table-wrap" style={{ maxHeight: 240 }}>
            <table>
              <thead>
                <tr>
                  <th>Hotkey</th>
                  <th>Weight</th>
                  <th>Score</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.hotkey} className={r.hotkey === myHotkey ? "mine" : ""}>
                    <td className="mono">
                      {r.hotkey.slice(0, 14)}…{r.hotkey === myHotkey ? " ★" : ""}
                    </td>
                    <td className="mono">{(r.weight * 100).toFixed(2)}%</td>
                    <td className="mono">
                      {r.score == null ? "—" : r.score.toFixed(4)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </section>
  );
}
