"""Data checks. Each check returns (status, message) with status OK, WARN or FAIL. A symbol's quality is BAD if any FAIL, DEGRADED if any WARN, else OK.
The cross-check against a second vendor is deliberately NOT here (owner decision, 26 Nov 2026: no paid source). Instead the data is cross-checked
against ITSELF: Yahoo's daily, hourly and 5-minute volumes must agree with each other within known tolerances."""
import numpy as np
import pandas as pd


def ok(msg="ok"):
    return ("OK", msg)


def warn(msg):
    return ("WARN", msg)


def fail(msg):
    return ("FAIL", msg)


def freshness(daily, ref_date, max_lag_days=1):
    """Last daily bar must not trail the market reference date (the latest bar date among the US symbols) by more than max_lag_days weekdays."""
    if daily is None or len(daily) == 0:
        return fail("no daily bars")
    last = pd.Timestamp(daily.index[-1]).tz_localize(None).normalize() if daily.index.tz is not None else pd.Timestamp(daily.index[-1]).normalize()
    lag = int(np.busday_count(last.date(), ref_date))
    if lag > max_lag_days:
        return fail(f"last daily bar {last.date()} is {lag} trading days behind {ref_date}")
    return ok(f"last daily bar {last.date()}")


def daily_gaps(daily, ref_dates, window=60):
    """Compare the last `window` sessions with the reference calendar (SPY's dates). Missing sessions are a WARN up to 2, FAIL beyond."""
    if daily is None or len(daily) == 0:
        return fail("no daily bars")
    have = set(pd.DatetimeIndex(daily.index).tz_localize(None).normalize() if daily.index.tz is not None else pd.DatetimeIndex(daily.index).normalize())
    exp = list(ref_dates)[-window:]
    start = min(have) if have else None
    missing = [d for d in exp if d not in have and start is not None and d >= start]
    if len(missing) > 2:
        return fail(f"{len(missing)} sessions missing in the last {window}: {[str(m.date()) for m in missing[:4]]}")
    if missing:
        return warn(f"{len(missing)} session(s) missing: {[str(m.date()) for m in missing]}")
    return ok()


def zero_volume(daily, window=60):
    v = daily["Volume"].tail(window)
    n = int((v <= 0).sum())
    return ok() if n == 0 else warn(f"{n} zero-volume daily bar(s) in the last {window}")


def outlier_volume(daily):
    v = daily["Volume"].astype(float).dropna()
    if len(v) < 25:
        return warn("fewer than 25 daily bars")
    med = v.iloc[-21:-1].median()
    if med <= 0:
        return warn("median volume is zero")
    r = v.iloc[-1] / med
    if r > 20 or r < 0.05:
        return warn(f"latest day is {r:.2f}x its 20-day median: verify (bad tick, halt, or corporate action)")
    return ok(f"latest day {r:.2f}x its 20-day median")


def split_suspect(daily):
    c = daily["Close"].astype(float)
    ch = c.pct_change().abs().tail(60)
    big = ch[ch > 0.35]
    if len(big):
        return warn(f"{len(big)} daily move(s) over 35 percent in the last 60 days ({big.index[-1].date()}): possible split, check adjusted data")
    return ok()


def hourly_completeness(hourly, tz, sessions=20, expected_full=7):
    """US regular session = 7 hourly bars (09:30 to 15:30); half days = 4. Any other count is named in the message (Yahoo drops an hourly bar now and then,
    for example TSLA on 5 Nov 2026 has 6). More than 2 odd sessions in the last 20 is a FAIL, 1 or 2 a WARN."""
    if hourly is None or len(hourly) == 0:
        return fail("no hourly bars")
    idx = hourly.index.tz_convert(tz) if hourly.index.tz is not None else hourly.index.tz_localize("UTC").tz_convert(tz)
    counts = pd.Series(1, index=idx).groupby(idx.date).sum().tail(sessions)
    odd = counts[~counts.isin([expected_full, 4])]
    desc = ", ".join(f"{d} has {int(n)}" for d, n in odd.items())
    if len(odd) > 2:
        return fail(f"{len(odd)} of the last {len(counts)} sessions have an odd number of hourly bars: {desc}")
    if len(odd):
        return warn(f"odd number of hourly bars: {desc} (a missing bar changes that day's 4H blocks)")
    return ok()


def intraday_coverage(daily, hourly, tz, sessions=10):
    """Median share of the consolidated daily volume that the hourly bars capture over the last complete sessions, plus the spread. Each stock has its own stable
    figure (for example about 0.9 for NVDA, about 0.7 for AMAT, which does more of its volume in the closing auction). Returns (median, lowest, highest, n) or None."""
    def day_sum(df):
        idx = df.index.tz_convert(tz) if df.index.tz is not None else df.index.tz_localize("UTC").tz_convert(tz)
        s = df["Volume"].astype(float).groupby(idx.date).sum()
        s.index = pd.to_datetime(s.index)
        return s
    dd = daily["Volume"].astype(float).copy()
    dd.index = pd.DatetimeIndex(dd.index).tz_localize(None).normalize() if dd.index.tz is not None else pd.DatetimeIndex(dd.index).normalize()
    hs = day_sum(hourly)
    j = pd.DataFrame({"daily": dd, "hourly": hs}).dropna()
    j = j[j["daily"] > 0].tail(sessions + 1).iloc[:-1]  # a zero-volume daily bar would divide to inf and break the JSON write
    if len(j) < 5:
        return None
    r = (j["hourly"] / j["daily"])
    return (float(r.median()), float(r.min()), float(r.max()), int(len(r)))


def intraday_vs_daily(daily, hourly, m5, tz, sessions=10):
    """Cross-check Yahoo against itself.
    (1) the 5-minute volume summed per day must equal the hourly sum (within 2 percent);
    (2) the hourly sum must be a stable share of the daily volume: median between 0.5 and 1.05 and a high-to-low spread under 0.6 of the median.
    Failing (1) or (2) means the intraday figures cannot be trusted. That is what happens for the London-listed ETFs (5-minute sums 3 to 4x the hourly)."""
    cov = intraday_coverage(daily, hourly, tz, sessions)
    if cov is None:
        return warn("fewer than 5 overlapping sessions to cross-check")
    med, lo, hi, n = cov
    msg = f"hourly bars hold {med:.2f} of the daily volume (range {lo:.2f} to {hi:.2f}, {n} sessions)"
    if m5 is not None and len(m5):
        def day_sum(df):
            idx = df.index.tz_convert(tz) if df.index.tz is not None else df.index.tz_localize("UTC").tz_convert(tz)
            return df["Volume"].astype(float).groupby(idx.date).sum()
        h, m = day_sum(hourly), day_sum(m5)
        both = pd.DataFrame({"h": h, "m": m}).dropna().tail(sessions + 1).iloc[:-1]
        if len(both) >= 5:
            r5 = float((both["m"] / both["h"]).median())
            msg += f"; 5-minute/hourly {r5:.2f}"
            if abs(r5 - 1.0) > 0.02:
                return fail(msg + ": 5-minute and hourly volumes disagree by more than 2 percent")
    if med < 0.5 or med > 1.05:
        return fail(msg + ": outside 0.5 to 1.05, intraday volume not usable")
    if med > 0 and (hi - lo) / med > 0.6:
        return fail(msg + ": unstable, intraday volume not usable")
    return ok(msg)


def price_units(daily, pence):
    """Registry says pence: the close should be in the hundreds or thousands. If not, the flag is wrong."""
    med = float(daily["Close"].tail(20).median())
    if pence and med < 100:
        return warn(f"registry says pence but median close is {med:.2f}")
    if not pence and med > 5000:
        return warn(f"registry says pounds/dollars but median close is {med:.0f} (pence?)")
    return ok(f"median close {med:.2f}")


def summarise(results):
    """results: dict name -> (status, message). Returns quality and the lists."""
    statuses = [s for s, _ in results.values()]
    q = "BAD" if "FAIL" in statuses else ("DEGRADED" if "WARN" in statuses else "OK")
    return {"quality": q,
            "failed": {k: m for k, (s, m) in results.items() if s == "FAIL"},
            "warnings": {k: m for k, (s, m) in results.items() if s == "WARN"},
            "passed": [k for k, (s, m) in results.items() if s == "OK"]}
