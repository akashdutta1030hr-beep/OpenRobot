/** Format ISO / unix timestamps for the dashboard. */

export function toDate(value?: string | number | null): Date | null {
  if (value === undefined || value === null || value === "") return null;
  if (typeof value === "number") {
    const ms = value > 1e12 ? value : value * 1000;
    const d = new Date(ms);
    return Number.isNaN(d.getTime()) ? null : d;
  }
  const d = new Date(value);
  return Number.isNaN(d.getTime()) ? null : d;
}

export function formatAbsolute(value?: string | number | null): string {
  const d = toDate(value);
  if (!d) return "—";
  return d.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export function formatRelative(value?: string | number | null, now = Date.now()): string {
  const d = toDate(value);
  if (!d) return "—";
  const diff = Math.round((d.getTime() - now) / 1000);
  const abs = Math.abs(diff);
  const rtf = new Intl.RelativeTimeFormat(undefined, { numeric: "auto" });
  if (abs < 60) return rtf.format(diff, "second");
  if (abs < 3600) return rtf.format(Math.round(diff / 60), "minute");
  if (abs < 86400) return rtf.format(Math.round(diff / 3600), "hour");
  if (abs < 86400 * 30) return rtf.format(Math.round(diff / 86400), "day");
  return rtf.format(Math.round(diff / (86400 * 30)), "month");
}

/** Format a duration in seconds as compact h/m/s. */
export function formatDuration(sec?: number | null): string {
  if (sec === undefined || sec === null || Number.isNaN(sec) || sec < 0) return "—";
  const s = Math.round(sec);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  if (h > 0) return `${h}h ${m}m`;
  if (m > 0) return `${m}m ${r}s`;
  return `${r}s`;
}

/** Best available "commitment time" for a miner submission. */
export function commitmentTime(m: {
  submitted_at?: string | null;
  commit_block_timestamp?: number | null;
  updated_at?: string | null;
}): string | number | null {
  return m.commit_block_timestamp ?? m.submitted_at ?? m.updated_at ?? null;
}
