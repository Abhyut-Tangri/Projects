# Recap Dashboard — Shared Architecture (SKILL.md)

## Purpose
One local, always-on dashboard hosting multiple independent "recap" tools (papers today;
stocks, fantasy football, and eventually voice control layered on top later). This doc is
the contract every tab follows. Following it should mean the shell itself never needs to
change again — new tabs are additive.

## 1. Stack
- **Backend:** FastAPI (Python), served locally via uvicorn, bound to 127.0.0.1 only.
- **Frontend:** static HTML/CSS/JS, no framework, no build step.
- **State/storage:** one shared SQLite file.
- **Cost:** zero paid-API dependency by default. Every module scores/ranks its items
  using a free, local scorer backend (see §9) — a rule-based one always available with
  no setup, and an optional local-LLM one (Ollama) for deeper reasoning, at your choice,
  never a metered cloud API call.

Rationale: fastest to build/iterate in a day, no packaging overhead for a personal local
tool, and a browser frontend leaves an easy path to voice control later (Web Speech API
or a WebSocket streaming into the same backend) without re-platforming.

## 2. Directory layout
```
recap_dashboard/
  main.py                  # shell: FastAPI app, module discovery, generic routes only
  core/
    dedup.py                # the ONLY code allowed to touch recap_state.db
    schema.py                # validates a module's output against the standard item shape
    scoring/
      __init__.py              # get_scorer(config) -> callable, shared by every module
      rules.py                  # default backend: keyword/category overlap, 0 setup, $0
      ollama.py                  # optional backend: local LLM via Ollama, $0, richer output
  config/
    roadmap.json              # declares every intended tab, built or not (see §3)
  modules/
    arxiv_papers/
      manifest.json            # {id, label, icon, nav_order}
      module.py                # implements run(config) -> list[dict]
      config.json              # module-owned defaults (keywords, categories, scorer choice)
    stocks/                    # Day 4, same shape
    fantasy/                    # Day 4, same shape
  static/
    index.html
    app.js
    style.css
  recap_state.db              # shared dedup store
```

## 3. Nav / placeholder tabs
`config/roadmap.json` lists every intended tab:
```json
[
  {"id": "arxiv_papers", "label": "Papers",   "status": "live"},
  {"id": "stocks",       "label": "Stocks",   "status": "planned", "note": "Coming Day 4"},
  {"id": "fantasy",      "label": "Fantasy",  "status": "planned", "note": "Coming Day 4"}
]
```
The shell renders nav from this file, checking whether `/modules/<id>/manifest.json`
actually exists. If it doesn't, the tab renders disabled/greyed with an empty-state card
("Not built yet — {note}") instead of erroring. Once a real module folder shows up, the
tab goes live automatically — no shell edit required.

## 4. Recap-module interface
A module is a folder under `/modules/<id>/` with:
- `manifest.json`: `{"id", "label", "icon", "nav_order"}`
- `module.py` exposing exactly one required entrypoint:
  ```python
  def run(config: dict) -> list[dict]:
      """Fetch, hard-filter (incl. dedup exclusion), score (via core/scoring, see §9),
      rank, and return today's items, already in final display order."""
  ```
- Optional `default_config() -> dict` / `config.json` for module-owned settings,
  including which scorer backend the module uses (`"scorer": "rules"` or `"ollama"`).
  The shell never inspects these — it just passes `config` through.

**Standard output item** (every module, any domain, same shape):
```json
{
  "id": "stable-unique-id",
  "title": "string",
  "source": "string (e.g. arxiv, NASDAQ, ESPN)",
  "summary": "2-4 sentence plain-language summary",
  "why_it_matters": "1-2 sentences, tailored to the user's stated interests",
  "url": "canonical link",
  "date": "ISO 8601",
  "score": 0-100,
  "tags": ["optional", "list"]
}
```
`id` must be stable run-to-run (same underlying item → same id) — it's the dedup key.

## 5. Dedup / state mechanism
One SQLite table, owned exclusively by `core/dedup.py`:
```sql
CREATE TABLE IF NOT EXISTS surfaced_items (
    module_id   TEXT NOT NULL,
    item_id     TEXT NOT NULL,
    surfaced_at TEXT NOT NULL,   -- first run that included it
    viewed_at   TEXT,             -- NULL until the user clicks the card
    PRIMARY KEY (module_id, item_id)
);
```
- `get_surfaced_ids(module_id) -> set[str]` — **modules** call this during their own
  filter stage, before ranking, to exclude anything already shown in a past run.
  Over-fetch raw candidates so excluding seen ones still leaves enough to fill the list.
- `mark_surfaced(module_id, item_ids)` — the **shell** calls this once, automatically,
  right after a module's `run()` returns. Modules never call it themselves.
- `mark_viewed(module_id, item_id)` — the **shell** calls this when the frontend reports
  a click.

This gives two separate guarantees: an item, once surfaced anywhere, is never re-fetched
into a future candidate pool (the no-overlap requirement) — and independently, within the
current list, cards show "not opened yet" vs "already opened" (§7's visual marker).

## 6. Ranking / selection pattern
Every module follows the same four-stage funnel, tuned per domain:
1. **Fetch** a raw candidate pool from the real source (over-fetch).
2. **Hard filter** — exclude already-surfaced ids, plus domain filters (date range,
   category, etc).
3. **Score** — 0–100 relevance, produced by a swappable **scorer backend** (see §9).
   Every module ships with the free `rules` backend as its default; a module can opt
   into the `ollama` backend instead for deeper, more nuanced scoring and richer
   `why_it_matters` text — still $0, just heavier. Whichever backend runs, cheap
   rule-based signals should still narrow the candidate pool before any slower backend
   evaluates the survivors.
4. **Select** — sort by score descending, take top-N, return in final order. The shell
   does not re-rank.

## 7. Panel rendering contract
Given a module's standard JSON (merged with dedup state by the shell), the frontend
renders a scrollable card list:
- Card = title (bold, links to `url`, opens in new tab + fires a `/view` ping) + source/
  date line + `summary` + `why_it_matters` as a highlighted callout.
- Unseen marker: dot/"NEW" badge when `viewed_at` is null; viewed cards render dimmed.
- Order = whatever the module returned; no client re-ranking in v1.
- Empty state (module returns `[]`, or tab not built per roadmap): centered message, no
  error styling.

## 8. Generic shell routes (identical for every tab)
- `GET /api/modules` → roadmap + discovered modules, drives nav.
- `GET /api/{module_id}/items` → calls `module.run(config)`, merges dedup state, calls
  `mark_surfaced`, returns standard items.
- `POST /api/{module_id}/refresh` → same, bypassing any cache.
- `POST /api/items/{module_id}/{item_id}/view` → calls `mark_viewed`.

## 9. Scoring backend contract
Shared, reusable by any module (arxiv today; stocks/fantasy later), lives entirely in
`core/scoring/` — never duplicated per-module.

**Common function signature**, implemented by every backend:
```python
def score_item(item: dict, config: dict) -> dict:
    """Returns {"score": int (0-100), "why_it_matters": str}."""
```

**Dispatcher** (`core/scoring/__init__.py`):
```python
def get_scorer(config: dict):
    """Reads config["scorer"] ("rules" | "ollama"), returns the matching
    score_item callable. Defaults to "rules" if unset or if "ollama" is
    requested but unreachable (log a warning, don't crash)."""
```

**Shipped backends:**
- **`rules`** (default, always available, $0, no setup): deterministic keyword-overlap
  and category-match scoring against the module's own `config.json` keywords/categories.
  No network call beyond the module's own data fetch. This is the baseline every module
  can rely on with zero external dependency.
- **`ollama`** (optional, $0, needs local setup): calls a local Ollama server
  (default `http://localhost:11434`) with the item's text plus the user's stated
  interests, asking for a 0–100 relevance score and a richer `why_it_matters`. Model
  name is config-driven (e.g. `"ollama_model": "llama3.1:8b"`). If the server isn't
  running, fall back to `rules` rather than failing the whole run.

A module selects its backend via its own `config.json`, e.g.:
```json
{"scorer": "rules"}
```
or
```json
{"scorer": "ollama", "ollama_model": "llama3.1:8b"}
```

This keeps the choice **per-module and per-user** — Day 4's Stocks/Fantasy modules get
the same free scoring options for free, just by pointing at `core/scoring` the same way.
Nothing in this contract requires an Anthropic API key or any paid service.

Adding Stocks/Fantasy on Day 4 = adding two folders under `/modules/` satisfying §4, plus
a `roadmap.json` update. Nothing in `main.py`, `core/`, or `static/` should change.
