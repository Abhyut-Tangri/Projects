# stocks_recap — Deferred Work

## Charts

TODO: full historical chart requires a time-series endpoint (Finnhub
`/stock/candle` or similar) — not wired in yet, deferred. The current
sparkline uses the only time-ordered points a single `/quote` call really
provides (prev close -> open -> current price); it's a placeholder chart
area, not a price history.

## Volume confirmation

TODO: the original spec called for flagging on move + above-average volume
(e.g. > 1.5x trailing 10-day average). Finnhub's `/quote` carries no volume
or history, so the flag criteria are price-move only for now. Wiring in
`/stock/candle` (same endpoint the charts need) would provide both volume
history and real sparkline data in one call.
