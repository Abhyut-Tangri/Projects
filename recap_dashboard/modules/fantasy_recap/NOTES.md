# fantasy_recap — FantasyPros Swap (LIVE)

FantasyPros is now the **live** primary data source (swapped 2026-07-07).
Only the internals of `fetch_raw_news_items()` in `module.py` changed —
everything downstream (classification, dedup, schema, registration) consumes
the normalized shape and was untouched.

## FantasyPros endpoint (live)

```
GET https://api.fantasypros.com/public/v2/json/nfl/news
```

⚠️ The originally planned path (`/v2/json/nfl/news`, no `/public`) returns
**403 Forbidden** with this key. The `/public/v2/...` prefix is the working
path — verified live 2026-07-07.

## Auth header

```
x-api-key: <FANTASYPROS_API_KEY>
```

Stored the same way stocks_recap handles Finnhub: `config.json` has
`"fantasypros_api_key": "${FANTASYPROS_API_KEY}"`, resolved from the env var
at run time — never hardcoded in source.

## Free-tier limits (observed live)

Responses carry `"public_api_limited": true, "tier": "free", "limit": 10`:

- **Every** endpoint (news, players, rankings) returns at most **10 rows per
  request**, regardless of the `limit` param. Pagination params (`page`,
  `offset`, `skip`) are ignored.
- The code still sends `?limit={max_articles}` so a paid key benefits with no
  code change, but effectively each run sees the 10 newest stories.
- `lookback_hours` was widened 72 → 336 (14 days) at swap time: the 10-item
  feed spans ~2 weeks in the offseason, so ESPN's 72h window (tuned for a
  high-volume feed) would usually leave the tab empty. Consider tightening
  back during the season or on a paid tier.

## Field mapping: FantasyPros -> normalized shape (as implemented)

| FantasyPros field | Normalized field | Notes |
|---|---|---|
| `id` (int) | `id` | prefixed: `fantasypros:{id}` (stable dedup key) |
| `title` | `title` | |
| `desc` | `desc` | (`impact` field exists but is not mapped — mapping kept 1:1 as planned) |
| `created` | `timestamp` | `"YYYY-MM-DD HH:MM:SS"` in UTC (confirmed via `created_formated`), converted to ISO 8601 |
| — | `source` | literal `"fantasypros"` |
| `link` | `url` | canonical FantasyPros article URL |
| (via ESPN enrichment) | `players` | see below — FantasyPros items carry no name field |
| (via ESPN enrichment) | `positions` | see below |

## Position/player enrichment decision: ESPN fallback retained

FantasyPros news items carry a `player_id` but **no player name or position**.
Both FantasyPros options for resolving it were evaluated live and rejected:

- `GET /public/v2/json/nfl/players` — free tier returns only the first 10 of
  ~8,500 entries (all DST teams, alphabetical) and **ignores the `player_id`
  filter param**, so it cannot resolve news items' player_ids.
- `GET /public/v2/json/nfl/{year}/consensus-rankings?position=X` — also capped
  at 10 rows per request (top ~10 per position), far too shallow for a lookup.

So the **ESPN injuries name→position lookup stays as the enrichment
fallback** (it covers every player on a current injury report, several hundred
names — much broader than 10-row FantasyPros responses). Since FantasyPros
doesn't tag names, matching is done by scanning each item's title+desc text
for known names from the lookup. Items whose players aren't in the lookup get
`players: []` / `positions: []`, and the classifier's existing text-based
position fallback handles them — same behavior as before for untagged items.

Revisit if the key is upgraded to a paid tier: the full players endpoint would
then give an exact `player_id → name/position` join, strictly better than
name-in-text matching.

## Filtering note

The skill-position / defensive-noise filter is unchanged and still applies.
FantasyPros' feed is fantasy-oriented but not purely skill-position (observed:
DL and CB stories in the live feed), so the defensive-player exclusion still
earns its keep. The priority-players bypass and dedup behave identically
across sources.

## Attribution (required by FantasyPros API terms) — DONE

The Fantasy tab shows a "Data via FantasyPros" footer. Implemented as a
generic manifest field (`"attribution"` in `manifest.json`) rendered by the
shell frontend under the card list — any future module with attribution terms
can use the same field.

## Error handling

Same graceful pattern as before: missing/invalid key, 403, 429/rate-limit, or
any fetch failure logs a warning and returns `[]` from
`fetch_raw_news_items()` — the tab renders the standard empty state, never a
crash.

---

## Archived: ESPN as primary source (fallback, no longer primary)

The previous source was ESPN's public no-auth NFL endpoints:

- News: `GET https://site.api.espn.com/apis/site/v2/sports/football/nfl/news?limit=N`
  — items mapped from `articles[]`: `id`→`espn:{id}`, `headline`→title,
  `description`→desc, `published`→timestamp, `links.web.href`→url, and
  athlete names from `categories[] where type=="athlete"`.
- Injuries: `GET .../nfl/injuries` — still in use today, but only as the
  name→position enrichment lookup described above.

If FantasyPros access is lost, the old news mapping above can be restored
inside `fetch_raw_news_items()` (see git history for the exact code).
