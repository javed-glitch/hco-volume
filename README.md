# hco-volume

Volume evidence for every symbol in the `hco-symbols` registry, checked before it is published.
Market data only: no positions, no costs, no accounts. Built 26 Nov 2026.

- **Read it:** https://javed-glitch.github.io/hco-volume/volume.json (full) and `status.json` (run summary and problems)
- **Symbols:** read from https://javed-glitch.github.io/hco-symbols/symbols.json on every run (falls back to `symbols_last_good.json`). Add a symbol to the registry and it appears here on the next run. The registry's `yahoo` field maps a symbol to its Yahoo ticker, `pence` and `etf` flags are respected.
- **Runs:** GitHub Action Mon-Fri at 16:00 UTC (mid-session) and 22:15 UTC (after the close).

## What is collected (Yahoo via yfinance)

| Interval | Kept | Used for |
|---|---|---|
| Daily | 5 years, growing | relative volume, up/down volume, accumulation flow, dollar volume |
| Hourly | 2 years, growing | 4-hour blocks (same construction as the chart), volume at swing lows and highs, volume profile |
| 5-minute | last 25 sessions | volume so far today against the same point on earlier sessions |

Raw bars are in `data/{daily,hourly,5m}/SYMBOL.csv` (UTC timestamps). Git history keeps every run, so past values can be replayed.

## What is calculated (`volume.json`)

Per symbol, every figure carries its **baseline** so "2x" always says "2x of what":
- `daily.rvol`: last day and last 5 days against the mean of the 20 days before
- `daily.up_down_volume`: volume on up days against down days, last 20 days
- `daily.flow`: on-balance-volume slope as a share of average daily volume (ACCUMULATION / NEUTRAL / DISTRIBUTION; the +-0.10 thresholds are placeholders, untested)
- `daily.dollar_volume`: mean close x volume, 20 days
- `intraday.rvol_so_far`: cumulative volume at this minute of the session against the median of the previous 15 sessions
- `intraday.extremes_4h`: volume spike, close position and age of the latest swing low and high (the numbers the floor check uses)
- `intraday.profile_60 / profile_120`: point of control and the 70 percent value area
- `intraday_coverage`: the share of the consolidated daily volume that the hourly bars capture (about 0.7 to 0.93 depending on the stock). Divide an intraday total by it to compare with a daily figure.

## The data checks

Each symbol gets a quality tag: **OK** (all checks pass), **DEGRADED** (a warning), **BAD** (a failure, do not rely on it).
Freshness against the market reference (SPY), missing sessions, zero-volume bars, outlier volume, possible splits, pence/pound units, hourly bar completeness
(names the odd day, for example TSLA 5 Nov 2026 has 6 hourly bars), and a **cross-check of Yahoo against itself**: 5-minute and hourly volume must agree to 2 percent
and the hourly bars must be a stable share of the daily volume. No second vendor is used (owner decision: no paid data).

Known Yahoo behaviour found while building this:
- Intraday bars hold only about 70 to 93 percent of the consolidated daily volume (the rest is auctions and extended hours), so intraday is only compared with intraday.
- London-listed ETFs: the 5-minute volume is 3 to 4 times the hourly, which is wrong, so intraday figures are not computed for them. They also carry an ETF warning (creation/redemption happens off screen).
- Yahoo sometimes drops an hourly bar, which changes that day's 4-hour blocks.

If more than 30 percent of symbols come out BAD, or the market reference is missing or more than 4 days old, the run fails and publishes nothing: the last good `volume.json` stays live.

## Run it yourself

```
pip install yfinance pandas numpy
python -m unittest discover -s tests
python collect.py
```

Alerts: a failed run shows red in GitHub Actions. A Telegram alert needs the two secrets `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` added to this repo (not set up).
