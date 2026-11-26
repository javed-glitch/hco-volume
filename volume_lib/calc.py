"""Pure calculation functions for the volume dataset. No network, no files: everything takes DataFrames so it can be unit tested.

Every figure says what it is measured against (its baseline) so '2x' never floats free of a denominator.
Bars are expected as DataFrames with columns Open, High, Low, Close, Volume and a DatetimeIndex (tz-aware for intraday).
Intraday bars from Yahoo cover only about 86 to 92 percent of the consolidated daily volume, so intraday figures are only ever
compared with other intraday figures, and daily with daily. Never mix them.
"""
import math
import numpy as np
import pandas as pd


def _clean(x):
    if x is None:
        return None
    try:
        if isinstance(x, (float, np.floating)):
            return None if (math.isnan(x) or math.isinf(x)) else float(x)
        if isinstance(x, (int, np.integer)):
            return int(x)
    except Exception:
        return None
    return x


def rvol_daily(daily, n_base=20):
    """Relative volume from DAILY bars. rvol_1d = last full day / mean of the n_base days before it.
    rvol_5d = mean of the last 5 days / mean of the n_base days before those 5. Needs n_base + 5 bars."""
    v = daily["Volume"].astype(float).dropna()
    if len(v) < n_base + 5:
        return {"rvol_1d": None, "rvol_5d": None, "baseline": f"mean of the {n_base} daily bars before", "n": len(v)}
    base1 = v.iloc[-(n_base + 1):-1].mean()
    base5 = v.iloc[-(n_base + 5):-5].mean()
    return {
        "rvol_1d": _clean(v.iloc[-1] / base1) if base1 > 0 else None,
        "rvol_5d": _clean(v.iloc[-5:].mean() / base5) if base5 > 0 else None,
        "last_day_volume": int(v.iloc[-1]),
        "avg_20d_volume": int(base1),
        "baseline": f"mean of the {n_base} daily bars before (consolidated daily volume)",
        "n": len(v),
    }


def updown_volume(daily, n=20):
    """Share of the last n days' volume that traded on up days (close >= previous close) against down days. ratio > 1 = more volume on up days."""
    d = daily.dropna(subset=["Close", "Volume"]).tail(n + 1)
    if len(d) < n + 1:
        return {"ratio": None, "up_share": None, "n": len(d) - 1}
    chg = d["Close"].diff().iloc[1:]
    vol = d["Volume"].iloc[1:].astype(float)
    up = vol[chg >= 0].sum()
    dn = vol[chg < 0].sum()
    tot = up + dn
    return {"ratio": _clean(up / dn) if dn > 0 else None, "up_share": _clean(up / tot) if tot > 0 else None, "n": n,
            "baseline": f"last {n} daily bars, up day = close at or above the previous close"}


def obv_flow(daily, n=20):
    """On-balance volume trend over the last n days, scaled so it reads as 'net shares bought per day as a share of the average daily volume'.
    +0.10 means roughly 10 percent of a normal day's volume is net buying each day. The ACCUMULATION / DISTRIBUTION labels use +-0.10, a PLACEHOLDER threshold, untested."""
    d = daily.dropna(subset=["Close", "Volume"]).tail(n + 1)
    if len(d) < n + 1:
        return {"flow": None, "label": None, "n": len(d) - 1}
    sign = np.sign(d["Close"].diff().fillna(0.0))
    obv = (sign * d["Volume"].astype(float)).cumsum().iloc[1:].values
    x = np.arange(len(obv), dtype=float)
    slope = np.polyfit(x, obv, 1)[0]
    avgv = d["Volume"].iloc[1:].astype(float).mean()
    flow = slope / avgv if avgv > 0 else None
    label = None if flow is None else ("ACCUMULATION" if flow > 0.10 else ("DISTRIBUTION" if flow < -0.10 else "NEUTRAL"))
    return {"flow": _clean(flow), "label": label, "n": n, "threshold": "+-0.10 placeholder",
            "baseline": f"slope of on-balance volume over {n} daily bars divided by the mean daily volume"}


def dollar_volume(daily, n=20):
    d = daily.dropna(subset=["Close", "Volume"]).tail(n)
    if len(d) < n:
        return {"avg_dollar_volume": None, "n": len(d)}
    return {"avg_dollar_volume": _clean((d["Close"] * d["Volume"]).mean()), "n": n, "baseline": f"mean of close x volume over {n} daily bars, in the quote currency"}


def intraday_rvol(m5, tz, n_sessions=15):
    """Volume so far in the latest session against the median of the same point (minutes since the session's first bar) in the previous n_sessions sessions.
    Uses 5-minute bars only. Returns None values when there is not enough history. 'complete' is True when the latest session has run to its end (>= 385 minutes)."""
    if m5 is None or len(m5) == 0:
        return {"rvol": None, "reason": "no 5-minute bars"}
    b = m5.copy()
    idx = b.index.tz_convert(tz) if b.index.tz is not None else b.index.tz_localize("UTC").tz_convert(tz)
    b.index = idx
    b["day"] = b.index.date
    days = sorted(b["day"].unique())
    if len(days) < 6:
        return {"rvol": None, "reason": "fewer than 6 sessions of 5-minute bars"}
    last = days[-1]
    cur = b[b["day"] == last]
    open_ts = cur.index[0]
    minute = int((cur.index[-1] - open_ts).total_seconds() // 60)
    cum_now = float(cur["Volume"].sum())
    prev = []
    for dd in days[-(n_sessions + 1):-1]:
        s = b[b["day"] == dd]
        if len(s) == 0:
            continue
        o = s.index[0]
        mins = (s.index - o).total_seconds() / 60.0
        prev.append(float(s["Volume"][mins <= minute].sum()))
    if len(prev) < 5:
        return {"rvol": None, "reason": "fewer than 5 prior sessions"}
    med = float(np.median(prev))
    return {"rvol": _clean(cum_now / med) if med > 0 else None, "session": str(last), "minutes_in": minute, "complete": minute >= 385,
            "n_baseline_sessions": len(prev),
            "baseline": f"median volume at the same minute of the session over the previous {len(prev)} sessions (5-minute bars, which cover about 90 percent of the daily volume)"}


def to_4h(hourly, tz):
    """Build 4-hour blocks from US hourly bars the way the chart does: hourly bars 1-4 of the session form block 1, the rest block 2."""
    h = hourly.copy()
    idx = h.index.tz_convert(tz) if h.index.tz is not None else h.index.tz_localize("UTC").tz_convert(tz)
    h.index = idx
    h["d"] = h.index.date
    h["pos"] = h.groupby("d").cumcount()
    h["blk"] = (h["pos"] >= 4).astype(int)
    g = h.groupby(["d", "blk"]).agg(ts=("Open", lambda x: x.index[0]), Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"),
                                    Close=("Close", "last"), Volume=("Volume", "sum")).reset_index(drop=True)
    return g


def extreme_volume(bars4h, lookback=60, vbase=20):
    """Volume on the latest swing low and swing high of the last `lookback` 4H blocks (the numbers the floor check uses).
    spike = the larger of the volume on the extreme bar and the bar before it, divided by the mean volume of the 20 bars before the extreme.
    close_in_range = where the extreme bar closed in its own range (0 = at the low, 1 = at the high)."""
    b = bars4h.reset_index(drop=True)
    out = {}
    if len(b) < vbase + 5:
        return {"low": None, "high": None}
    w = b.iloc[-lookback:] if len(b) >= lookback else b
    for name, col, fn in (("low", "Low", np.argmin), ("high", "High", np.argmax)):
        j = int(fn(w[col].values))
        i = w.index[j]
        if i < vbase:
            out[name] = None
            continue
        base = b["Volume"].iloc[i - vbase:i].mean()
        spike = max(b["Volume"].iloc[i], b["Volume"].iloc[i - 1]) / base if base > 0 else None
        rng = b["High"].iloc[i] - b["Low"].iloc[i]
        cir = (b["Close"].iloc[i] - b["Low"].iloc[i]) / rng if rng > 0 else None
        out[name] = {"time": str(b["ts"].iloc[i]), "price": _clean(b[col].iloc[i]), "spike": _clean(spike), "close_in_range": _clean(cir),
                     "bars_ago": int(len(b) - 1 - i), "baseline": "mean volume of the 20 4-hour blocks before the extreme (hourly bars, about 90 percent of consolidated volume)"}
    return out


def volume_profile(hourly, last_price, sessions=60, value_area=0.70, bin_pct=0.005):
    """Where the volume traded: point of control (busiest price) and the value area holding 70 percent of volume, from the last `sessions` sessions of hourly bars.
    Each bar's volume goes to the bin of its typical price (high+low+close)/3. Bins are 0.5 percent of the last price wide."""
    h = hourly.copy()
    if len(h) == 0 or last_price is None or last_price <= 0:
        return {"poc": None, "val": None, "vah": None}
    idx = h.index.tz_localize(None) if h.index.tz is not None else h.index
    h.index = idx
    days = sorted(set(h.index.date))
    keep = set(days[-sessions:])
    h = h[[d in keep for d in h.index.date]]
    if len(h) < 10:
        return {"poc": None, "val": None, "vah": None}
    tp = ((h["High"] + h["Low"] + h["Close"]) / 3.0).values
    vol = h["Volume"].astype(float).values
    width = last_price * bin_pct
    lo = tp.min()
    k = np.floor((tp - lo) / width).astype(int)
    nb = k.max() + 1
    tot = np.bincount(k, weights=vol, minlength=nb)
    c = int(np.argmax(tot))
    lo_i = hi_i = c
    acc = tot[c]
    target = value_area * tot.sum()
    while acc < target and (lo_i > 0 or hi_i < nb - 1):
        up = tot[hi_i + 1] if hi_i < nb - 1 else -1
        dn = tot[lo_i - 1] if lo_i > 0 else -1
        if up >= dn:
            hi_i += 1
            acc += tot[hi_i]
        else:
            lo_i -= 1
            acc += tot[lo_i]
    ctr = lambda i: lo + (i + 0.5) * width
    return {"poc": _clean(ctr(c)), "val": _clean(lo + lo_i * width), "vah": _clean(lo + (hi_i + 1) * width), "sessions": min(sessions, len(days)),
            "baseline": f"hourly bars of the last {min(sessions, len(days))} sessions, typical-price bins of 0.5 percent, value area = 70 percent of volume"}
