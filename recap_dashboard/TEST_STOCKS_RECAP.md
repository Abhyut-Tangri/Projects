# Testing the Stocks Recap Module

## Quick Start

### 1. Get a Finnhub API Key (Free Tier)

Visit https://finnhub.io and sign up for a free account.
Free tier includes: 60 API calls/minute, no daily limit, no credit card required.

### 2. Set the API Key

```bash
export FINNHUB_API_KEY="your_api_key_from_finnhub"
```

### 3. Run the Dashboard

```bash
source .venv/bin/activate
python3 main.py
```

Visit http://127.0.0.1:8420 and click the **Stocks** tab.

You should see real market data with today's major index moves and notable stock moves.

---

## Testing Without an API Key

The module gracefully handles missing API keys and returns an empty list:

```bash
# Module returns empty list, no crashes
python3 -c "from modules.stocks_recap.module import run; print(run({}))"
```

For full-pipeline testing with mock data, run:

```bash
source .venv/bin/activate
python3 test_with_mock.py  # located in the scratchpad
```

This simulates real market data and verifies:
- Schema validation ✓
- Dedup filtering ✓
- View state tracking ✓
- Full scoring pipeline ✓

---

## Verification Checklist

### ✓ Structure & Discovery
- [x] Module folder exists: `modules/stocks_recap/`
- [x] Manifest.json with id, label, icon, nav_order
- [x] module.py with `run(config)` function
- [x] config.json with API key and watchlist
- [x] Stocks tab appears in nav (with or without API key)

### ✓ Error Handling
- [x] Missing API key → graceful empty list
- [x] Invalid API key → graceful empty list
- [x] Network timeout → graceful empty list
- [x] Malformed response → graceful empty list

### ✓ Data Pipeline
With a real API key:
- [ ] Fetches index quotes (S&P 500, Nasdaq, Dow Jones)
- [ ] Fetches watchlist quotes
- [ ] Filters by thresholds (±1% for indices, ±3% for stocks)
- [ ] Groups related moves into sector themes
- [ ] Scores and ranks items
- [ ] Returns valid JSON matching schema

### ✓ Dedup Integration
- [x] Calls `core.dedup.get_surfaced_ids()` in filter stage
- [x] Excludes previously shown items
- [x] Integrates with main.py's `mark_surfaced()` flow
- [x] Mock test confirms dedup prevents re-surfacing

### ✓ Compliance
- [x] Observational language only ("moved", "notable", "worth watching")
- [x] No directives ("buy", "sell", recommendations)
- [x] No price targets or prediction claims
- [x] Tags for navigability

---

## Customizing the Watchlist

Edit `modules/stocks_recap/config.json`:

```json
{
  "watchlist": ["YOUR", "CUSTOM", "TICKERS"],
  "stock_threshold_pct": 3.0,
  "index_threshold_pct": 1.0,
  "top_n": 8
}
```

Restart the app for changes to take effect.

---

## Troubleshooting

### "Finnhub API key not configured"
Set the environment variable:
```bash
export FINNHUB_API_KEY="your_key_here"
source .venv/bin/activate
python3 main.py
```

### Stocks tab shows empty
1. Check that API key is set: `echo $FINNHUB_API_KEY`
2. Verify the key is valid by testing at https://finnhub.io
3. Check that today's market is open (module only surfaces notable moves)
4. Check the terminal for any warnings

### Module not discovered
Verify files exist:
```bash
ls -la modules/stocks_recap/
# Should show: manifest.json, module.py, config.json
```

---

## Next Steps

1. **Optional: Add more data sources** (combine Finnhub with other APIs)
2. **Optional: Persist historical data** to show trends over time
3. **Optional: User-customizable watchlist UI** (currently hardcoded in config)
4. **Optional: Sentiment analysis** on news (requires NLP setup)
