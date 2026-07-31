import type { ReactNode } from "react";

export type AppView =
  | "overview"
  | "miners"
  | "weights"
  | "dataset"
  | "queue"
  | "mine"
  | "settings";

const NAV: { id: AppView; label: string; hint: string }[] = [
  { id: "overview", label: "Overview", hint: "Round pulse" },
  { id: "miners", label: "Miners", hint: "All submissions" },
  { id: "weights", label: "Weights", hint: "Emission map" },
  { id: "dataset", label: "Dataset", hint: "Train / val" },
  { id: "queue", label: "Queue", hint: "Status board" },
  { id: "mine", label: "My Miner", hint: "Pinned hotkey" },
  { id: "settings", label: "Settings", hint: "Preferences" },
];

export function TopNav({
  view,
  onChange,
  counts,
  right,
}: {
  view: AppView;
  onChange: (v: AppView) => void;
  counts?: Partial<Record<AppView, number | string>>;
  right?: ReactNode;
}) {
  return (
    <div className="nav-shell">
      <nav className="top-nav" aria-label="Primary">
        {NAV.map((item) => {
          const active = view === item.id;
          const count = counts?.[item.id];
          return (
            <button
              key={item.id}
              type="button"
              className={`nav-item ${active ? "active" : ""}`}
              onClick={() => onChange(item.id)}
              title={item.hint}
            >
              <span className="nav-label">{item.label}</span>
              {count !== undefined && count !== "" ? (
                <span className="nav-count">{count}</span>
              ) : null}
            </button>
          );
        })}
      </nav>
      {right ? <div className="nav-right">{right}</div> : null}
    </div>
  );
}

export function Segmented<T extends string>({
  value,
  onChange,
  options,
  label,
}: {
  value: T;
  onChange: (v: T) => void;
  options: { id: T; label: string; count?: number }[];
  label?: string;
}) {
  return (
    <div className="seg-wrap">
      {label ? <div className="seg-label">{label}</div> : null}
      <div className="seg" role="group" aria-label={label || "options"}>
        {options.map((opt) => (
          <button
            key={opt.id}
            type="button"
            className={`seg-btn ${value === opt.id ? "active" : ""}`}
            onClick={() => onChange(opt.id)}
          >
            {opt.label}
            {typeof opt.count === "number" ? <span className="seg-count">{opt.count}</span> : null}
          </button>
        ))}
      </div>
    </div>
  );
}

export function ToggleChip({
  active,
  onClick,
  children,
}: {
  active: boolean;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <button type="button" className={`toggle-chip ${active ? "active" : ""}`} onClick={onClick}>
      {children}
    </button>
  );
}
