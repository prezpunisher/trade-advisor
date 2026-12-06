// Shared helpers for the Daybook pages: a refresh toolbar on each section heading, and date lists folded into weeks
// (this month) and months (older), newest first, so long histories don't mean endless scrolling.
//
//   UI.tools(h2, { reload, run, runLabel, updated, staleHours })   adds "Updated X ago · ↻ Reload · ↻ Run update"
//   UI.grouped(id, rows, { date, render, summary, empty })         -> HTML: one <details> per week/month
//   UI.wire(container, id)                                         remembers which groups are open (call after render)
//   UI.issue(repo, title, body)                                    prefilled GitHub issue URL (owner-only jobs)
window.UI = (() => {
  const TZ = "America/Chicago";
  const MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const MONTH = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  const css = document.createElement("style");
  css.textContent = `
  .ui-tools { display: inline-flex; gap: 6px; align-items: center; flex-wrap: wrap; margin-left: auto; font-size: 12px; font-weight: 400; }
  h2 .ui-tools { margin-left: auto; }
  .ui-tools .ui-age { color: var(--text-muted, #7a7974); }
  .ui-tools .ui-age.stale { color: var(--warn, #b7791f); font-weight: 600; }
  .ui-tools button, .ui-tools a { font: inherit; font-size: 12px; padding: 2px 8px; border: 1px solid var(--border, #e3e2dd); border-radius: 999px;
    background: var(--surface-1, #fff); color: var(--text-primary, #111); cursor: pointer; text-decoration: none; white-space: nowrap; }
  .ui-tools button:hover, .ui-tools a:hover { border-color: var(--text-muted, #7a7974); }
  .ui-tools button[disabled] { opacity: .5; cursor: progress; }
  details.ui-grp { border: 1px solid var(--border, #e3e2dd); border-radius: 12px; background: var(--surface-1, #fff); margin: 8px 0; }
  details.ui-grp > summary { cursor: pointer; padding: 10px 14px; display: flex; gap: 10px; align-items: baseline; flex-wrap: wrap; list-style: none; }
  details.ui-grp > summary::-webkit-details-marker { display: none; }
  details.ui-grp > summary::before { content: "▸"; color: var(--text-muted, #7a7974); transition: transform .15s; display: inline-block; }
  details.ui-grp[open] > summary::before { transform: rotate(90deg); }
  details.ui-grp > summary b { font-weight: 600; }
  details.ui-grp > summary .ui-sum { color: var(--text-secondary, #52514e); font-size: 13px; }
  details.ui-grp > .ui-body { padding: 0 10px 10px; overflow-x: auto; }
  details.ui-grp > .ui-body > .card, details.ui-grp > .ui-body table { margin: 0; }
  .ui-pos { color: var(--pos, #1f9e6e); } .ui-neg { color: var(--neg, #e34948); }`;
  document.head.appendChild(css);

  // ---- dates (all in Central Time)
  const ctParts = d => Object.fromEntries(new Intl.DateTimeFormat("en-US", { timeZone: TZ, year: "numeric", month: "2-digit", day: "2-digit" })
    .formatToParts(d).map(x => [x.type, x.value]));
  const todayIso = () => { const p = ctParts(new Date()); return `${p.year}-${p.month}-${p.day}`; };
  const iso = v => typeof v === "string" ? v.slice(0, 10) : (() => { const p = ctParts(v); return `${p.year}-${p.month}-${p.day}`; })();
  const utc = s => new Date(Date.UTC(+s.slice(0, 4), +s.slice(5, 7) - 1, +s.slice(8, 10)));
  const monday = s => { const d = utc(s), back = (d.getUTCDay() + 6) % 7; d.setUTCDate(d.getUTCDate() - back); return d.toISOString().slice(0, 10); };
  const short = s => `${MON[+s.slice(5, 7) - 1]} ${+s.slice(8, 10)}`;

  // newest first: this month's rows by week, older rows by month
  function periods(rows, dateOf) {
    const thisMonth = todayIso().slice(0, 7), out = new Map();
    for (const r of rows) {
      const d = iso(dateOf(r));
      if (!/^\d{4}-\d{2}-\d{2}$/.test(d)) continue;
      const wk = monday(d);
      const key = d.slice(0, 7) === thisMonth || wk.slice(0, 7) === thisMonth ? "w" + wk : "m" + d.slice(0, 7);
      if (!out.has(key)) out.set(key, []);
      out.get(key).push(r);
    }
    const thisWeek = "w" + monday(todayIso());
    return [...out.entries()].sort((a, b) => (b[0].slice(1) > a[0].slice(1) ? 1 : -1)).map(([key, rs]) => {
      let label;
      if (key[0] === "w") {
        const end = utc(key.slice(1)); end.setUTCDate(end.getUTCDate() + 4);
        label = key === thisWeek ? `This week (${short(key.slice(1))} – ${short(end.toISOString())})` : `Week of ${short(key.slice(1))}`;
      } else label = `${MONTH[+key.slice(6, 8) - 1]} ${key.slice(1, 5)}`;
      return { key, label, rows: rs };
    });
  }

  // remembered open/closed state per list (this browser tab session); default: newest group open
  const KEY = id => "ui-open:" + location.pathname + ":" + id;
  const loadOpen = id => { try { const v = sessionStorage.getItem(KEY(id)); return v ? new Set(JSON.parse(v)) : null; } catch (e) { return null; } };
  const saveOpen = (id, set) => { try { sessionStorage.setItem(KEY(id), JSON.stringify([...set])); } catch (e) {} };

  function grouped(id, rows, { date, render, summary, empty = "Nothing yet." }) {
    if (!rows.length) return `<div class="empty">${empty}</div>`;
    const ps = periods(rows, date), open = loadOpen(id);
    return ps.map((p, i) => {
      const isOpen = open ? open.has(p.key) : i === 0;
      return `<details class="ui-grp" data-ui-key="${esc(p.key)}"${isOpen ? " open" : ""}>
        <summary><b>${esc(p.label)}</b><span class="ui-sum">${summary ? summary(p.rows) : `${p.rows.length} rows`}</span></summary>
        <div class="ui-body">${render(p.rows)}</div></details>`;
    }).join("");
  }

  function wire(container, id) {
    if (!container) return;
    container.querySelectorAll("details.ui-grp").forEach(d => d.addEventListener("toggle", () => {
      const set = new Set([...container.querySelectorAll("details.ui-grp[open]")].map(x => x.dataset.uiKey));
      saveOpen(id, set);
    }));
  }

  // ---- section toolbar
  const ago = d => {
    const m = Math.round((Date.now() - d.getTime()) / 60000);
    if (m < 1) return "just now";
    if (m < 60) return `${m} min ago`;
    const h = Math.round(m / 60);
    if (h < 48) return `${h} h ago`;
    return `${Math.round(h / 24)} days ago`;
  };

  function tools(h2, { reload, run, runLabel = "↻ Run update", runTitle = "", updated, staleHours, note } = {}) {
    if (!h2) return;
    let box = h2.querySelector(".ui-tools");
    if (!box) { box = document.createElement("span"); box.className = "ui-tools"; h2.appendChild(box); h2.style.flexWrap = "wrap"; }
    const parts = [];
    if (updated) {
      const d = updated instanceof Date ? updated : new Date(updated);
      if (!isNaN(d)) {
        const stale = staleHours && (Date.now() - d.getTime()) / 3600000 > staleHours;
        const when = d.toLocaleString("en-US", { timeZone: TZ, weekday: "short", month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
        parts.push(`<span class="ui-age${stale ? " stale" : ""}" title="Data updated ${esc(when)} CT${stale ? " — older than expected" : ""}">${stale ? "⚠ " : ""}Updated ${esc(ago(d))}</span>`);
      }
    } else if (note) parts.push(`<span class="ui-age">${esc(note)}</span>`);
    if (reload) parts.push(`<button type="button" data-ui-reload title="Fetch the latest published data now">↻ Reload</button>`);
    if (run) parts.push(`<a href="${esc(run)}" target="_blank" rel="noopener" title="${esc(runTitle || "Opens a prefilled GitHub issue; submit it to rerun the job that produces this data")}">${esc(runLabel)}</a>`);
    box.innerHTML = parts.join("");
    const b = box.querySelector("[data-ui-reload]");
    if (b) b.onclick = async () => { b.disabled = true; b.textContent = "Reloading…"; try { await reload(); } finally { b.disabled = false; b.textContent = "↻ Reload"; } };
  }

  const issue = (repo, title, body = "") =>
    `https://github.com/prezpunisher/${repo}/issues/new?` + new URLSearchParams({ title, body }).toString();

  // common summary: count, won, P&L
  function pnlSummary(rows, pnl = r => r.pnl, won = r => (pnl(r) || 0) > 0, unit = "trade") {
    const vals = rows.map(pnl).filter(v => v != null && !isNaN(v));
    const tot = vals.reduce((a, v) => a + v, 0), w = rows.filter(won).length;
    const money = `${tot >= 0 ? "+" : "−"}$${Math.abs(Math.round(tot)).toLocaleString()}`;
    return `${rows.length} ${unit}${rows.length === 1 ? "" : "s"}` + (vals.length ? ` · ${w} won · <span class="${tot >= 0 ? "ui-pos" : "ui-neg"}">${money}</span>` : "");
  }

  return { tools, grouped, wire, issue, periods, pnlSummary, todayIso, esc };
})();
