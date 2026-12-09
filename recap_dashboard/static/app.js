// Recap Dashboard frontend — nav from /api/modules, cards per SKILL.md §7.

const nav = document.getElementById("nav");
const panelTitle = document.getElementById("panel-title");
const panelBody = document.getElementById("panel-body");
const refreshBtn = document.getElementById("refresh-btn");

let modules = [];
let active = null;

function esc(s) {
  const div = document.createElement("div");
  div.textContent = s ?? "";
  return div.innerHTML;
}

async function init() {
  modules = await (await fetch("/api/modules")).json();
  renderNav();
  const first = modules.find((m) => m.built) || modules[0];
  if (first) selectTab(first.id);
  else panelBody.innerHTML = '<div class="empty-state">No modules configured.</div>';
}

function renderNav() {
  nav.innerHTML = "";
  for (const m of modules) {
    const btn = document.createElement("button");
    btn.className = "nav-item" + (m.built ? "" : " disabled");
    btn.dataset.id = m.id;
    const icon = m.manifest?.icon ? m.manifest.icon + " " : "";
    btn.innerHTML =
      esc(icon + m.label) +
      (m.built ? "" : '<span class="soon">soon</span>');
    btn.addEventListener("click", () => selectTab(m.id));
    nav.appendChild(btn);
  }
}

function setActiveNav() {
  document
    .querySelectorAll(".nav-item")
    .forEach((el) => el.classList.toggle("active", el.dataset.id === active));
}

async function selectTab(id, refresh = false) {
  active = id;
  setActiveNav();
  const meta = modules.find((m) => m.id === id) || {};
  panelTitle.textContent = meta.label || id;
  refreshBtn.hidden = !meta.built;

  if (!meta.built) {
    panelBody.innerHTML = `<div class="empty-state">Not built yet — ${esc(meta.note || "coming soon")}</div>`;
    return;
  }

  panelBody.innerHTML = `<div class="empty-state">${refresh ? "Refreshing…" : "Loading…"}</div>`;
  try {
    const resp = await fetch(
      refresh ? `/api/${id}/refresh` : `/api/${id}/items`,
      refresh ? { method: "POST" } : undefined
    );
    if (!resp.ok) throw new Error((await resp.json()).detail || resp.statusText);
    const data = await resp.json();
    if (active !== id) return; // user switched tabs mid-fetch
    renderCards(data);
  } catch (err) {
    if (active !== id) return;
    panelBody.innerHTML = `<div class="empty-state">Couldn't load this tab: ${esc(err.message)}</div>`;
  }
}

// Optional manifest "attribution" field -> small footer under the card list
// (source terms, e.g. FantasyPros, require visible attribution on the tab)
function appendAttribution(moduleId) {
  const label = modules.find((m) => m.id === moduleId)?.manifest?.attribution;
  if (!label) return;
  const footer = document.createElement("div");
  footer.className = "attribution";
  footer.textContent = label;
  panelBody.appendChild(footer);
}

function renderCards(data) {
  if (!data.items.length) {
    const msg =
      data.status === "live" ? "Nothing new today." : `Not built yet — ${data.note || "coming soon"}`;
    panelBody.innerHTML = `<div class="empty-state">${esc(msg)}</div>`;
    appendAttribution(data.module_id);
    return;
  }
  panelBody.innerHTML = "";
  const list = document.createElement("div");
  list.className = "card-list";
  let lastSection = null;
  for (const item of data.items) {
    // Optional per-item "section" field groups consecutive items under a header
    if (item.section && item.section !== lastSection) {
      const header = document.createElement("h4");
      header.className = "section-header";
      header.textContent = item.section;
      list.appendChild(header);
      lastSection = item.section;
    }
    list.appendChild(renderCard(data.module_id, item));
  }
  panelBody.appendChild(list);
  appendAttribution(data.module_id);
}

// Optional per-item "sparkline" field: array of price points -> tiny inline
// SVG. Sparse/missing data degrades to a muted "chart unavailable" label.
function renderSparkline(points) {
  const pts = Array.isArray(points) ? points.filter((p) => Number.isFinite(p)) : [];
  if (pts.length < 2) {
    const span = document.createElement("span");
    span.className = "spark-unavailable";
    span.textContent = "chart unavailable";
    return span;
  }
  const w = 72, h = 20, pad = 2;
  const min = Math.min(...pts), max = Math.max(...pts);
  const range = max - min || 1; // flat series renders as a horizontal line
  const coords = pts
    .map((p, i) => {
      const x = pad + (i * (w - 2 * pad)) / (pts.length - 1);
      const y = h - pad - ((p - min) / range) * (h - 2 * pad);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  svg.setAttribute("width", w);
  svg.setAttribute("height", h);
  svg.classList.add("sparkline");
  const line = document.createElementNS("http://www.w3.org/2000/svg", "polyline");
  line.setAttribute("points", coords);
  svg.appendChild(line);
  return svg;
}

function renderCard(moduleId, item) {
  const card = document.createElement("article");
  card.className = "card" + (item.viewed_at ? " viewed" : "");
  card.innerHTML = `
    <div class="card-top">
      <h3><a href="${esc(item.url)}" target="_blank" rel="noopener">${esc(item.title)}</a></h3>
      <span class="new-badge" ${item.viewed_at ? "hidden" : ""}>NEW</span>
      <span class="score">${item.score}</span>
    </div>
    <div class="meta">${esc(item.source)} · ${esc(item.date)}${
      item.tags?.length ? " · " + item.tags.map((t) => `<span class="tag">${esc(t)}</span>`).join(" ") : ""
    }</div>
    <p class="summary">${esc(item.summary)}</p>
    <div class="why">${esc(item.why_it_matters)}</div>`;
  if ("sparkline" in item) {
    card.querySelector(".meta").appendChild(renderSparkline(item.sparkline));
  }
  card.querySelector("a").addEventListener("click", () => {
    fetch(`/api/items/${moduleId}/${encodeURIComponent(item.id)}/view`, { method: "POST" });
    card.classList.add("viewed");
    card.querySelector(".new-badge").hidden = true;
  });
  return card;
}

refreshBtn.addEventListener("click", () => selectTab(active, true));

// --- Voice control (additive layer; capture + TTS happen server-side) ---

const voiceBtn = document.getElementById("voice-btn");
const voiceIndicator = document.getElementById("voice-indicator");
const toast = document.getElementById("toast");
const VOICE_RECORD_MS = 8000; // mirrors max_seconds=8 on the backend
let voiceBusy = false;
let toastTimer = null;

function setVoiceState(state) {
  voiceIndicator.className = state; // idle | listening | thinking
}

function showToast(msg) {
  toast.textContent = msg;
  toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (toast.hidden = true), 3000);
}

async function triggerVoice() {
  if (voiceBusy) return; // client-side guard; server 409s as the backstop
  voiceBusy = true;
  setVoiceState("listening");
  // Recording always runs the full cap (no early stop signal), so the
  // listening->thinking transition is a fixed timer, not a poll.
  const toThinking = setTimeout(() => setVoiceState("thinking"), VOICE_RECORD_MS);
  try {
    const resp = await fetch("/api/voice/command", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ current_tab: active || "" }),
    });
    if (!resp.ok) {
      const detail = (await resp.json().catch(() => ({}))).detail;
      throw new Error(detail || resp.statusText);
    }
    const data = await resp.json();
    if (data.action === "navigate") {
      selectTab(data.tab_id);
    } else if (data.action === "refresh") {
      if (data.tab_id === active) {
        renderCards({ module_id: data.tab_id, status: "live", items: data.items });
      } else {
        selectTab(data.tab_id); // backend cache already holds the fresh items
      }
    } else if (data.action === "none") {
      showToast(data.text ? `Didn't catch that: “${data.text}”` : "Didn't catch that");
    }
    // speak: audio plays server-side, nothing visual to do
  } catch (err) {
    showToast(`Voice command failed: ${err.message}`);
  } finally {
    clearTimeout(toThinking);
    setVoiceState("idle");
    voiceBusy = false;
  }
}

voiceBtn.addEventListener("click", triggerVoice);
document.addEventListener("keydown", (e) => {
  if (e.metaKey && e.shiftKey && e.code === "Space") {
    e.preventDefault();
    triggerVoice();
  }
});

// --- Voice history panel ("notifications dropdown", not a page) ---

const historyBtn = document.getElementById("voice-history-btn");
const historyPanel = document.getElementById("voice-history-panel");
const historyList = document.getElementById("voice-history-list");
const historyClearBtn = document.getElementById("voice-history-clear");

function relTime(iso) {
  const s = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)}m ago`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
  return `${Math.floor(s / 86400)}d ago`;
}

function renderHistory(entries) {
  historyList.innerHTML = "";
  if (!entries.length) {
    historyList.innerHTML = '<div class="history-empty">No voice commands yet.</div>';
    return;
  }
  for (const entry of entries) {
    const row = document.createElement("button");
    // "none" rows reuse the shell's existing viewed-card dimming (§7)
    row.className = "history-row" + (entry.action === "none" ? " viewed" : "");
    row.innerHTML = `
      <span class="history-time">${esc(relTime(entry.ts))}</span>
      <span class="history-transcript">${esc(entry.transcript || "(empty)")}</span>
      <span class="history-result">${esc(entry.result_summary || "")}</span>`;
    row.addEventListener("click", () => {
      if ((entry.action === "navigate" || entry.action === "refresh") && entry.tab_id) {
        selectTab(entry.tab_id); // current tab state, not a replay of old data
        closeHistory();
      } else {
        row.classList.add("flash");
        setTimeout(() => row.classList.remove("flash"), 600);
      }
    });
    historyList.appendChild(row);
  }
}

async function openHistory() {
  historyPanel.hidden = false;
  historyList.innerHTML = '<div class="history-empty">Loading…</div>';
  try {
    const data = await (await fetch("/api/voice/history?limit=20")).json();
    renderHistory(data.entries);
  } catch {
    historyList.innerHTML = '<div class="history-empty">Couldn’t load history.</div>';
  }
}

function closeHistory() {
  historyPanel.hidden = true;
}

historyBtn.addEventListener("click", () => {
  historyPanel.hidden ? openHistory() : closeHistory();
});

historyClearBtn.addEventListener("click", async () => {
  const resp = await fetch("/api/voice/history/clear", { method: "POST" });
  if (resp.ok) renderHistory([]);
  else showToast("Couldn't clear history");
});

document.addEventListener("click", (e) => {
  if (!historyPanel.hidden && !historyPanel.contains(e.target) && !historyBtn.contains(e.target)) {
    closeHistory();
  }
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeHistory();
});

init();
