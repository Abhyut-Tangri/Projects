# T0.3 — Data source decision (APPROVED by user 2026-12-04: nflverse for history, ESPN for live)

Based on `source-eval-nflverse.md` and `source-eval-espn.md` (subagent findings; not independently re-verified by me).

## Decision
| Role | Source | Why |
|---|---|---|
| **History (source of truth)** | nflverse `play_by_play_{season}.parquet` (GitHub releases) | CC-BY-4.0, 1999→present, all needed columns present incl. EPA/WP, one file per season, low ToS risk |
| **Live** | ESPN `site.api.espn.com` summary endpoint, polled every 5–10 s | Only free source with in-game plays + drive structure; `max-age=1` freshness |
| **Live backfill** | ESPN core plays endpoint (`max-age=900`, not for live polling) | Fills gaps/revisions |
| **Post-game reconciliation** | nflverse (updates ~1 h after games) | Replace ESPN-derived rows with canonical history once available |

## Consequences
- ESPN has no EPA and no timeouts-remaining field; we compute EPA ourselves (T2.3) and track timeouts by counting timeout plays.
- ESPN plays and WP are revised after the fact → poller must upsert by play id + content hash (T1.4), not append.
- No ETag/Last-Modified → dedupe must be content-based.
- WP/EPA must come from our own model on both sources so live and historical are consistent (T2.2).

## Risks / posture
- **ESPN ToS:** terms prohibit scripted access; enforcement unlikely for personal local use, risk rises if data is shared or redistributed. Posture: local-only, low poll rate, generic User-Agent, no redistribution of ESPN payloads, adapter isolated and swappable. Live feature is optional; the product still works fully on nflverse alone.
- **nflverse:** attribution required; underlying NFL data has no explicit authorization; commercial use needs legal review. Pin files by checksum (old seasons occasionally rebuilt).
- **Data traps to encode as tests (T1.3/T2.1):** missing spread silently defaults to 1.5; spread is home-positive while score differential is possession-relative; OT is `qtr=5`; ~3% non-play rows; IDs stored as floats.

## Open items (not verified by the evals)
- NFL rule changes by season (OT format, kickoff rules) → needed for `rules.py`.
- How nflfastR's WP model is defined (features) → needed to benchmark ours in T2.2.
- ESPN live latency not measured (no live game during probing). Plan: record a real game Sun 2026-12-06 for fixtures (T1.5).
