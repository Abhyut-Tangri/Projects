# T0.2 Live source evaluation: ESPN unofficial endpoints and alternatives

Date probed: 2026-12-04 (UTC). Probe scripts and payload samples are kept outside the repo (session scratchpad).
All fetched content was treated as untrusted data; nothing from payloads was executed or followed as instructions.

## Recommendation (short)

- **Primary live source: ESPN `site.api.espn.com` summary endpoint** (`/apis/site/v2/sports/football/nfl/summary?event=<id>`), with the scoreboard endpoint for game discovery. One call returns drives, nested plays, the win-probability array, and score/clock state.
- **Fallback / backfill: ESPN `sports.core.api.espn.com` plays endpoint** (same underlying data, flatter, adds participants and per-play probability refs). After the game, reconcile against **nflverse/nflreadpy play-by-play**, which is the system of record for history and EPA.
- ESPN does **not** supply EPA. Compute EPA ourselves (nflfastR-style model) or take it from nflverse after the game. WP is available live from ESPN.
- Legal risk is real but low-consequence for strictly personal, local, non-redistributed, polite use (see section 4). It is not zero, and ESPN's terms literally prohibit automated access.

## 1. Endpoints probed

All requests used `User-Agent: game-autopsy-research/0.1 (personal local analytics)`, spaced about 1 s apart. Total about 10 requests to ESPN. No 429s, no auth, no cookies.

| Endpoint | Result |
|---|---|
| `GET site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard` | 200. Week 13, 2026 regular season, 14 events. `?dates=YYYYMMDD` works (used `20250209` to find Super Bowl LIX, event `401671889`). |
| `GET site.api.espn.com/apis/site/v2/sports/football/nfl/summary?event=401671889` | 200, about 510 KB. Keys: `boxscore, drives, winprobability, scoringPlays, header, gameInfo, leaders, injuries, odds, pickcenter, meta, standings, news, videos, broadcasts, format, article, againstTheSpread, wallclockAvailable`. |
| `GET sports.core.api.espn.com/v2/sports/football/leagues/nfl/events/401671889/competitions/401671889/plays?limit=400` | 200, about 530 KB, all 187 plays in one page (`count 187, pageSize 400`). Without a large `limit` the default page is small and you must paginate (`pageCount` is given). |
| `.../competitions/<id>/probabilities/<playId>` and `.../probabilities?limit=3` | 200. Per-play WP (home/away/tie), `lastModified`, `source: feed`. Collection has `count 187`. |

Test game: Super Bowl LIX (2025-02-09), event/competition id `401671889` (event id equals competition id for NFL).

**Live game: not probed.** At probe time the only game of the week already played (KC @ LAR, `401873096`, Thursday night) was `STATUS_FINAL`; all others were `STATUS_SCHEDULED` (next kickoffs 2026-12-06 18:00Z). Every latency/update-frequency statement below is therefore inferred from headers and documented behavior, not observed. **T0.2 follow-up: record a real Sunday window (2026-12-06) with a 5-10 s poll of one game to measure true lag and any mid-game schema oddities.**

## 2. Schema (observed on the completed game)

### Summary endpoint, `drives.previous[].plays[]` (186 plays)
Keys present on every play: `id, sequenceNumber, type{id,text,abbreviation}, text, awayScore, homeScore, period{number}, clock{displayValue}, scoringPlay, priority, modified, wallclock, teamParticipants[{id,order,type: offense|defense}], isPenalty, statYardage, start, end, isTurnover`. Sometimes: `scoringType`, `pointAfterAttempt`.
- `start` / `end`: `down, distance, yardLine, yardsToEndzone, downDistanceText ("1st & 10 at KC 33"), shortDownDistanceText, possessionText, team{id}`.
- `clock` here has only `displayValue` ("6:08"); `period` only `number`.
- Drive object: `id, description ("3 plays, 7 yards, 1:39"), team, start{period,clock,yardLine,text}, end{...}, timeElapsed, yards, isScore, offensivePlays, result ("PUNT"), displayResult, plays[]`. A drive is also exposed as `$ref` from each core-API play.
- The drives array in `summary` is under the key `previous`; the in-progress drive is expected under `current` during a live game (not observed; needs the live probe).

### Core API play (187 plays)
Superset of the above plus: `$ref`, `shortText`, `alternativeText`, `shortAlternativeText`, `scoreValue`, `clock.value` (seconds remaining in period, e.g. 777.0), `team{$ref}` (the offense), `participants[{athlete $ref, position $ref, order, type: passer|receiver|tackler...}]` (155 of 187 plays), `probability{$ref}`, `drive{$ref}` (186 of 187), `start/end` as above. Almost everything else is `$ref` links that need extra calls; the flattening convenience lives in `summary`.
- Core API URLs in payloads include some `http://` and an internal-looking `sports.core.api.espn.pvt` host in summary team refs. Do not follow `$ref`s blindly; rewrite host and scheme.

### Win probability
- `summary.winprobability`: array of `{homeWinPercentage, tiePercentage, playId}`, 187 entries. Values are **home** win prob; away = 1 - home - tie. 186 of 187 `playId`s match a play `id` in `drives`; the one extra entry (`4016718891`, the first sequence) has no corresponding play in the drives list (likely the pre-game/coin-toss row).
- Core API `probabilities/<playId>` adds `awayWinPercentage`, `lastModified`, `sequenceNumber`.
- Play IDs are `<eventId><sequence>` strings (e.g. `401671889129`, `40167188940`); `sequenceNumber` is `<seq>00` (e.g. `"12900"`). Treat both as opaque strings; **sort by numeric `sequenceNumber`, not by id string or drive order.**

### Not present
- **No EPA / expected points** anywhere in summary or core plays (searched the raw JSON for `epa` and `expectedpoints`: none). WP only.
- **No timeouts-remaining field per play.** Timeouts appear only as plays (`Timeout` 8, `Official Timeout` 17, text such as "Official Timeout at 11:21."; the team that called a `Timeout` must be parsed from text). Remaining counts have to be derived or taken from the boxscore/situation block.
- No tracking, formation, air-yards, pass location detail, or play-clock data. Pass depth/direction exists only inside free-text ("short middle").
- Play types are ESPN's own taxonomy (21 types in this game, e.g. `Pass Reception`, `Rush`, `Sack`, `Penalty`, `End Period`, `Two-minute warning`). It is coarser than nflverse's and lumps some distinctions; mapping to nflverse `play_type` will be needed.

## 3. Latency, caching, rate limits

Observed response headers:

| Host/endpoint | `Cache-Control` | ETag / Last-Modified |
|---|---|---|
| site.api scoreboard | `max-age=3` | none |
| site.api summary | `max-age=1` | none |
| core plays / probabilities | `max-age=900, stale-while-revalidate=7200` (Varnish) | none |

- **No ETag or Last-Modified**, so conditional GETs are not available. De-duplicate client-side using `sequenceNumber` and `modified`.
- Cache headers imply: site.api is meant to be near-real-time (1-3 s edge cache), so poll it every 5-10 s at most. The **core API plays endpoint advertises a 15 min cache with 2 h stale-while-revalidate; it is almost certainly too stale/uneven for live use**. Use it for backfill, not as the live feed. (Not verified live; confirm during the Sunday recording.)
- `summary.meta` exposes `gameState` (`post` here), `lastUpdatedAt`, `firstPlayWallClock`, `lastPlayWallClock`, `syncUrl` (`client.espncdn.com/fauxcast/...`) and a `gp_topic` pub/sub topic. Play `wallclock` (UTC) lets us measure real feed lag against real time once we record a live game. Note: the completed game's play `modified` values are later than `wallclock` (the data got corrected/edited after the fact; e.g. play 129 `wallclock` 23:44Z vs `modified` 02:47Z-04:25Z the next day), so plays and WP can be revised after first publication.
- Rate limits: none observed at about 10 requests over 30 s. No documented limit exists. Plan on one game at 5-10 s polling (6-12 req/min) and back off on 429/5xx. Do not poll finished/scheduled games.
- Expected latency (industry experience, not measured here): ESPN's play feed typically trails the TV broadcast by tens of seconds, and plays often appear first with provisional text/score that gets amended. Verify.

## 4. ToS / licensing risk (stated plainly)

- These endpoints are **unofficial, undocumented, with no SLA, no key, and no license**. ESPN's old public developer API was shut down; the hidden `site.api`/`core` endpoints are what its own site and apps use.
- The Disney Terms of Use (disneytermsofuse.com, fetched 2026-12-04; ESPN is a Disney Product) grant a "limited, non-exclusive... license... for your personal, noncommercial use only", with "no right to reproduce, distribute... or transform any Disney Product", and the restrictions list says you may not "**access, monitor, copy or extract the Disney Products using a robot, spider, script, or other automated means ... data mining or web scraping or otherwise compiling... any collection of data, data set or database**" (carve-out only for public search engines). It also bars use in connection with AI/ML training or testing, and bars overburdening the service.
- Plain reading: **a script polling ESPN and storing the result in a local database is a literal violation of the written terms**, even for personal use. Practical reality: enforcement against low-volume personal use is rare; the realistic consequences are an IP block or the endpoint changing/closing, and in theory an account-level or legal complaint, which is very unlikely for local hobby use. The risk rises sharply if the data is redistributed, published, shown in a public app, monetized, or used for ML/AI model training.
- Mitigations we should adopt: personal/local only; never republish raw ESPN payloads or ship them in the repo or a public dataset; low poll rate; descriptive generic User-Agent; cache locally and do not re-fetch; keep ESPN behind a single adapter so it can be swapped; keep ESPN-derived tables clearly separate from nflverse data; do not feed ESPN text into model training.
- I did not find a robots.txt check or special ESPN API terms to rely on; assume the general Disney terms apply.

## 5. Schema-stability and gap risks

1. **Unversioned, can change without notice.** The `v2` path is stable in practice (long-lived and widely used by community wrappers), but field sets, `$ref` host names (`.pvt` leak) and nesting have shifted before. Mitigation: store raw JSON per poll, validate with a lenient schema, alert on missing required keys.
2. **Post-hoc edits.** Plays/WP are modified after publication (observed `modified` hours after `wallclock`). The live store must upsert by `id`, keep the latest `modified`, and treat the nflverse reconcile as the final truth.
3. **IDs and ordering.** Ids are strings; sequence numbers are strings; `winprobability` has one extra leading entry with no matching play. Drives in `summary` are grouped (`previous`, presumably `current`), so a flat order must be rebuilt by `sequenceNumber`.
4. **Missing fields.** No EPA, no timeouts remaining, no play-level formation/air yards, no `clock.value` in the summary version (only in core), `participants` present on 155 of 187 plays only, `drive` ref missing on 1 play. Penalty/special-teams plays lack structure (yardage and decline status in text).
5. **Taxonomy mismatch** with nflverse (play types, down/distance for kickoffs, 2-pt tries via `pointAfterAttempt`). Needed for any joint model or backtest.
6. **Home/away convention.** WP is home-based; the Super Bowl "home" team was PHI (team id 21), so do not assume the listed first team is home.
7. **Live behavior unverified** (see section 1): provisional plays, rescinded plays after penalties, and possible out-of-order sequence arrivals during a game are untested.
8. **Single-point-of-failure** (one vendor, no SLA). Hence the fallback below.

## 6. Alternatives

| Option | What it gives | Live? | ToS / licensing risk |
|---|---|---|---|
| **nflverse / nflreadpy** (`nflreadpy` 0.1.5, successor to nfl_data_py) | Full cleaned PBP with EPA, WP, CPOE, etc. from the nflfastR pipeline. Release assets `play_by_play_2026.parquet/.csv/.rds` were last updated 2026-12-04 05:31Z, roughly an hour after the Thursday game finished. | **No, post-game (about nightly during the season, plus mid-day updates).** Not usable for in-game, fine for history and reconcile. | Low. Public GitHub releases; license terms not verified in this task; the nflverse project distributes the data openly for community research (underlying NFL data rights remain the NFL's; stay personal/non-commercial and give credit). Check the nflverse data license/attribution page before any publishing. |
| **NFL.com / GSIS feeds** (the old `static.nfl.com/liveupdate/game-center/<id>/<id>_gtd.json`, `api.nfl.com` v1/v3 with token, the Next Gen Stats site) | Richest official data (full PBP, personnel, tracking on NGS). | Historically very good live; the old liveupdate JSON was removed years ago and `api.nfl.com` requires rotating tokens extracted from the web app. | **High.** Not licensed for scraping; NFL ToS prohibit automated access; token extraction adds circumvention risk and breakage. Not recommended. |
| **Other free unofficial feeds** (e.g. Yahoo Sports internal JSON, CBS/Fox Sports scoreboards, nflcdn mirrors, community-hosted ESPN mirrors) | Mostly scoreboard-level or thinner PBP. | Some are live. | Similar or worse than ESPN: no license, ToS prohibit automation, less community maintenance, schemas shift. Add nothing over ESPN. |
| **Community wrappers around ESPN** (e.g. `espn-api`, `sportsdataverse`/`sportsdataverse-py` and its `espn_nfl_pbp` helpers) | Same ESPN data, plus some parsing; sportsdataverse also publishes historical ESPN-derived PBP datasets. | Same as ESPN | Same ESPN ToS exposure (they just wrap it). Useful as schema reference and for historical ESPN-derived files. |
| **Paid APIs** (mention only): SportsDataIO, Sportradar, Stats Perform/Genius Sports, MySportsFeeds, The Odds API | Licensed live PBP with SLAs. | Yes | Contractual and clean, but paid; out of scope for this project. |

## 7. Decision

- **Live:** ESPN `site.api` `summary?event=<id>` (poll 5-10 s during in-progress games only; scoreboard once a minute to find game ids and `status.type.name`). Persist raw JSON plus normalized plays upserted by `id`/`sequenceNumber`.
- **Fallback if ESPN breaks, blocks us, or lags:** (a) ESPN core `plays` + `probabilities` collection for backfill of the same game; (b) degrade the "live" product to **post-game within about an hour via nflreadpy**. We do not adopt NFL.com/GSIS because of ToS and token-circumvention risk.
- **EPA:** not available live from ESPN. Options: compute with nflfastR-equivalent model from ESPN's `start` state (down, distance, yardsToEndzone, clock, score, timeouts we derive); label live EPA as approximate; replace with nflverse EPA post-game.
- **History:** nflreadpy parquet (2023-2025 PBP plus current season) is the primary store for historical autopsies. ESPN is used only for live and for the WP series cross-check.
- **Open items before T1:** (1) run a real live recording on Sunday 2026-12-06 and measure feed lag, `current` drive shape, and provisional-play revisions; (2) confirm whether core `plays` is usable live despite `max-age=900`; (3) accept the ToS-risk posture above explicitly.
