# Build Spec / Prompt for Fable 5 (Claude Code)

Read `SKILL.md` in this repo's root first, in full, before writing any code. It defines
the shared shell contract, the module interface, the dedup mechanism, the ranking
pattern, the rendering contract, and the scoring backend contract (§9). Everything below
must conform to it — do not invent a different module interface or a different state
store, and do not introduce any paid/metered API call anywhere in this app.

## Today's scope: shell + arxiv reader panel

### Part A — Dashboard shell
- FastAPI app (`main.py`), served on `127.0.0.1:8420` via uvicorn.
- Static frontend (`static/index.html`, `app.js`, `style.css`) — plain HTML/CSS/JS, no
  build tooling.
- Persistent left-sidebar or top-tab nav, built dynamically from `GET /api/modules`
  (merging `config/roadmap.json` with whatever's actually in `/modules/`).
- Seed `config/roadmap.json` with three entries: `arxiv_papers` (status `live`),
  `stocks` and `fantasy` (status `planned`, note "Coming Day 4"). Planned tabs render
  disabled with a "not built yet" empty state — don't error, don't 404.
- Implement `core/dedup.py` exactly per SKILL.md §5 (SQLite table `surfaced_items`,
  functions `get_surfaced_ids`, `mark_surfaced`, `mark_viewed`).
- Implement `core/scoring/` exactly per SKILL.md §9: a dispatcher (`get_scorer`) plus
  two backends, `rules.py` and `ollama.py`. This is shared infrastructure, not part of
  the arxiv module — Day 4's Stocks/Fantasy modules will import from here too.
- Implement the four generic routes from SKILL.md §8. These must be domain-agnostic —
  they should work unmodified once Stocks/Fantasy modules exist later.
- Module discovery: on startup, scan `/modules/*/manifest.json`, dynamically import each
  sibling `module.py`. No hardcoded module list in `main.py`.

### Part B — arxiv reader module (`modules/arxiv_papers/`)
Use the **real** arxiv API — `http://export.arxiv.org/api/query` — no mocked/simulated
data anywhere.

**Fetch:** Query per-category, sorted by `submittedDate` descending, e.g.:
```
http://export.arxiv.org/api/query?search_query=cat:cs.AI&start=0&max_results=75&sortBy=submittedDate&sortOrder=descending
```
Parse the Atom XML response (use `feedparser` — simplest reliable option). Do keyword
matching locally against title+abstract rather than trying to encode it into arxiv's
query syntax; category-only queries are more reliable to fetch, then filter client-side.

**Ask me for my actual categories/keywords before finalizing `config.json`** — don't
guess my research interests. Store them as the module's `default_config()`, e.g.:
```json
{
  "categories": ["cs.AI", "cs.CL", "cs.LG"],
  "keywords": ["agents", "reasoning", "..."],
  "lookback_days": 3,
  "top_n": 8,
  "scorer": "rules"
}
```
Default `"scorer"` to `"rules"` — do not default to `"ollama"` even if Ollama happens to
be installed, since the user should opt into the heavier backend deliberately.

**Filter (hard):**
- Exclude anything in `get_surfaced_ids("arxiv_papers")`. Dedup key = arxiv ID with the
  version suffix stripped (`2507.01234v2` → `2507.01234`), so revisions of an
  already-shown paper don't reappear as "new."
- Restrict to `lookback_days`.

**Score:** Use the shared scorer contract from SKILL.md §9 — do not build a one-off
scoring function inside this module.
- **`rules` backend (default):** keyword-overlap count (title+abstract vs the module's
  `keywords`) plus a flat bonus for category match, normalized to 0–100. Deterministic,
  no network call beyond the arxiv fetch itself, zero cost.
- **`ollama` backend (optional, user-selected):** for a deeper pass, call a local Ollama
  server (`http://localhost:11434`, model configurable via `"ollama_model"`) with the
  abstract plus my stated keywords, asking for a 0–100 relevance score and a richer,
  more specific `why_it_matters`. If the server isn't reachable, log a warning and fall
  back to `rules` rather than failing the run.
- **Do not call the Anthropic API from this module, or anywhere in this app, at
  runtime.** The app must have zero paid-API dependency by default.
- **Do not use citation count or any velocity/popularity metric** — meaningless for
  papers days old.
- Whichever backend is active, run a cheap keyword/category pre-filter first to shrink
  the candidate pool (e.g. to ~25–30) before the `ollama` backend (if selected) evaluates
  the survivors — it's slower than `rules`, so don't run it over the full raw pool.

**Select:** sort by score descending, take `top_n`, return in that order.

**Wire into shared contracts:** `run(config)` returns the standard item list from
SKILL.md §4 — do not add ad hoc fields the shell doesn't know about. Let the shell (not
this module) call `mark_surfaced` after `run()` returns, per the interface split in
SKILL.md §5.

### Exact JSON schema for a paper item
```json
{
  "id": "2507.01234",
  "title": "Paper Title",
  "source": "arxiv",
  "summary": "2-4 sentence plain-language summary of the paper.",
  "why_it_matters": "1-2 sentences on why this is relevant to my stated interests.",
  "url": "https://arxiv.org/abs/2507.01234",
  "date": "2026-07-03",
  "score": 87,
  "tags": ["cs.AI", "agents"]
}
```

### Part C — Card rendering
Wire the arxiv output into the shared card list from SKILL.md §7: title links out +
fires the view ping, source/date line, summary, `why_it_matters` as a highlighted strip,
unseen dot vs dimmed-viewed based on `viewed_at`.

## Realistic for today vs. defer

**Today:**
- Full shell: dynamic nav, roadmap-driven empty/coming-soon states, module
  auto-discovery, shared SQLite dedup, generic routes.
- Both scorer backends (`rules` and `ollama`) implemented behind the shared dispatcher
  in `core/scoring/`, with `rules` as the default — no Anthropic API key anywhere.
- arxiv module end-to-end: live API fetch → keyword pre-filter → scoring (via whichever
  backend is configured) → top-N → standard schema → dedup-excluded → rendered cards
  with unseen/viewed markers.
- Manual "Refresh" button per tab. Basic CSS. No auth (localhost, single user).

**Defer — flag these explicitly rather than half-building them:**
- Voice control — needs its own stack decision (Web Speech API vs. local Whisper) and
  is a separate design pass, not a bolt-on today.
- Stocks and Fantasy modules (Day 4) — each needs its own data-source/auth decision
  (market data API, ESPN fantasy auth) before it can follow the module interface.
- Any scheduling/cron auto-refresh — today is manual-refresh only.
- Retry/backoff and rate-limit handling beyond basic try/except on arxiv fetches and
  optional Ollama calls.
- A history/archive browser UI for past runs (the dedup DB retains everything, but
  there's no UI to browse it yet — only the current run's list is shown).
- Multi-user, remote access, or anything beyond localhost.
- Cross-tab search, "mark all read," or client-side re-sorting — v1 renders whatever
  order the module returns.
- Any additional scorer backend beyond `rules`/`ollama` (e.g. a hosted API) — the
  dispatcher pattern should make adding one later a small, isolated change if ever
  wanted, but building it isn't in scope today.
