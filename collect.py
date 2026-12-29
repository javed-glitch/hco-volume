#!/usr/bin/env python3
"""hco-volume collector. Reads the symbol list from the hco-symbols registry, pulls daily / hourly / 5-minute bars from Yahoo,
runs the data checks, calculates the volume evidence and writes volume.json and status.json.

Rules (same pattern as the gravity board):
  - symbols come from the registry; if it is unreachable the last good copy (symbols_last_good.json) is used; if neither exists the run stops
  - if the market reference (SPY) is missing or stale, the run FAILS and publishes nothing, so the last good volume.json stays live
  - the same happens when more than 30 percent of symbols fail a CORE check (no bars, stale, bad prices), or more than 60 percent are BAD for any reason
  - a symbol whose only failure is the hourly cross-check is still tagged BAD and gets no intraday figures, but does not block the others (29 Dec 2026)
  - London listings are checked for freshness against London's own last session (FTSE 100), so a UK bank holiday is not read as stale data (29 Dec 2026)
  - nothing here ever places an order or touches an account; it is market data only (no positions, no costs)
Usage: python3 collect.py            (run from the repo root)
"""
import json, os, sys, time, datetime as dt, urllib.request, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import yfinance as yf

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from volume_lib import calc, checks

REG_URL = os.environ.get("SYMBOLS_URL", "https://javed-glitch.github.io/hco-symbols/symbols.json")
GAP = float(os.environ.get("VOLUME_GAP", "1.0"))
KEEP_5M_SESSIONS = 25
US_TZ, UK_TZ = "America/New_York", "Europe/London"
CORE_LIMIT, ANY_LIMIT = 0.30, 0.60


def stop_reason(blocks, total):
    """Why this run must not be published, or None. blocks = {symbol: block with quality and checks.failed}."""
    bad = [b for b in blocks.values() if b["quality"] == "BAD"]
    core = [b for b in bad if set(b["checks"]["failed"]) != {"intraday_vs_daily"}]
    n = max(1, total)
    if len(core) / n > CORE_LIMIT: return f"{len(core)} of {total} symbols fail a core check"
    if len(bad) / n > ANY_LIMIT: return f"{len(bad)} of {total} symbols BAD"
    return None


def uk_reference(ftse, us_date):
    """Last London session, from the FTSE 100. Falls back to the US date (the old, stricter test) if it is missing or more than 5 days older, so a dead feed still shows as stale."""
    if ftse is None or not len(ftse): return us_date
    d = pd.Timestamp(ftse.index[-1]).date()
    return d if 0 <= (us_date - d).days <= 5 else us_date


def load_registry():
    cache = os.path.join(ROOT, "symbols_last_good.json")
    try:
        with urllib.request.urlopen(REG_URL, timeout=30) as r:
            reg = json.loads(r.read().decode("utf-8"))
        if not reg.get("symbols"):
            raise ValueError("empty registry")
        json.dump(reg, open(cache, "w"), indent=1)
        return reg, "registry"
    except Exception as e:
        print("registry unreachable:", e)
    if os.path.exists(cache):
        return json.load(open(cache)), "last good copy"
    print("ABORT: no registry and no last good copy")
    sys.exit(1)


def read_csv(path, tz):
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    if df.empty:
        return None
    idx = pd.to_datetime(df["ts"], utc=True).dt.tz_convert(tz)
    df = df.drop(columns=["ts"])
    df.index = pd.DatetimeIndex(idx)
    return df


def write_csv(path, df):
    out = df.copy()
    out.index = pd.DatetimeIndex(out.index).tz_convert("UTC")
    out.insert(0, "ts", out.index.strftime("%Y-%m-%dT%H:%M:%SZ"))
    out.to_csv(path, index=False)


def settled(h):
    """Drops bars Yahoo has not finished (blank close, part of the volume). It can show yesterday like that overnight; used as is, the price is blank and the volume ratio far too low (29 Dec 2026)."""
    return h.dropna(subset=["Close"]) if h is not None and "Close" in h else h


def fetch(ysym, interval, period, tries=3):
    for k in range(tries):
        try:
            h = settled(yf.Ticker(ysym).history(period=period, interval=interval, auto_adjust=False))
            if h is not None and len(h):
                return h[["Open", "High", "Low", "Close", "Volume"]]
        except Exception as e:
            print(f"  fetch {ysym} {interval}: {e}")
        time.sleep(2 + 3 * k)
    return None


def merge(old, new, tz, keep_sessions=None):
    if new is not None:
        new = new.copy()
        new.index = new.index.tz_convert(tz)
    if old is None:
        df = new
    elif new is None:
        df = old
    else:
        df = pd.concat([old, new])
        df = df[~df.index.duplicated(keep="last")].sort_index()
    if df is not None and keep_sessions:
        days = sorted(set(df.index.date))
        keep = set(days[-keep_sessions:])
        df = df[[d in keep for d in df.index.date]]
    return df


def main():
    t0 = time.time()
    now = dt.datetime.now(dt.timezone.utc)
    reg, reg_src = load_registry()
    syms = reg["symbols"]
    print(f"{len(syms)} symbols from the {reg_src} (registry updated {reg.get('updated')})")
    for sub in ("daily", "hourly", "5m"):
        os.makedirs(os.path.join(ROOT, "data", sub), exist_ok=True)

    # market reference calendar: SPY daily dates
    spy = fetch("SPY", "1d", "6mo")
    if spy is None or len(spy) < 30:
        print("ABORT: SPY reference missing")
        sys.exit(1)
    ref_dates = pd.DatetimeIndex(spy.index).tz_localize(None).normalize() if spy.index.tz is not None else pd.DatetimeIndex(spy.index).normalize()
    ref_date = ref_dates[-1].date()
    age = (now.date() - ref_date).days
    if age > 4:
        print(f"ABORT: market reference {ref_date} is {age} days old")
        sys.exit(1)

    uk_date = uk_reference(fetch("^FTSE", "1d", "1mo"), ref_date)

    out, counts = {}, {"OK": 0, "DEGRADED": 0, "BAD": 0}
    for s in syms:
        sym, ysym = s["sym"], s.get("yahoo") or s["sym"]
        us = s.get("ccy") == "$"
        tz = US_TZ if us else UK_TZ
        etf = bool(s.get("etf"))
        pence = bool(s.get("pence"))
        print(f"{sym} ({ysym})", flush=True)
        block = {"sym": sym, "yahoo": ysym, "group": s.get("group"), "etf": etf, "tz": tz, "source": "yahoo (yfinance)",
                 "fetched_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "price_unit": "GBX" if pence else ("USD" if us else "GBP")}
        daily = fetch(ysym, "1d", "5y"); time.sleep(GAP)
        hourly = fetch(ysym, "1h", "2y"); time.sleep(GAP)
        m5 = fetch(ysym, "5m", "60d"); time.sleep(GAP)
        if daily is None:
            block.update({"quality": "BAD", "checks": {"failed": {"fetch": "no daily bars from Yahoo"}, "warnings": {}, "passed": []}})
            out[sym] = block; counts["BAD"] += 1
            continue
        daily = merge(read_csv(os.path.join(ROOT, "data", "daily", f"{sym}.csv"), tz), daily, tz)
        hourly = merge(read_csv(os.path.join(ROOT, "data", "hourly", f"{sym}.csv"), tz), hourly, tz) if hourly is not None else read_csv(os.path.join(ROOT, "data", "hourly", f"{sym}.csv"), tz)
        m5 = merge(read_csv(os.path.join(ROOT, "data", "5m", f"{sym}.csv"), tz), m5, tz, KEEP_5M_SESSIONS) if m5 is not None else read_csv(os.path.join(ROOT, "data", "5m", f"{sym}.csv"), tz)
        write_csv(os.path.join(ROOT, "data", "daily", f"{sym}.csv"), daily)
        if hourly is not None: write_csv(os.path.join(ROOT, "data", "hourly", f"{sym}.csv"), hourly)
        if m5 is not None: write_csv(os.path.join(ROOT, "data", "5m", f"{sym}.csv"), m5)

        # is the latest daily bar a partial session (run during the trading day)?
        local_now = now.astimezone(pd.Timestamp.now(tz=tz).tz)
        last_day = pd.Timestamp(daily.index[-1]).date()
        close_h = (16, 20) if us else (16, 40)
        partial = (last_day == local_now.date()) and ((local_now.hour, local_now.minute) < close_h) and local_now.weekday() < 5
        dfull = daily.iloc[:-1] if partial else daily
        block["partial_today"] = bool(partial)
        block["last_daily_bar"] = str(last_day)
        block["price_last"] = calc._clean(float(daily["Close"].iloc[-1]))
        if m5 is not None and len(m5): block["last_intraday_bar"] = str(m5.index[-1])

        res = {}
        res["freshness"] = checks.freshness(dfull if not partial else daily, ref_date if us else uk_date)
        if us:
            res["daily_gaps"] = checks.daily_gaps(daily, ref_dates)
        res["zero_volume"] = checks.zero_volume(dfull)
        res["outlier_volume"] = checks.outlier_volume(dfull)
        res["split_suspect"] = checks.split_suspect(daily)
        res["price_units"] = checks.price_units(daily, pence)
        intraday_ok = False
        if hourly is not None and len(hourly) and m5 is not None and len(m5):
            iv = checks.intraday_vs_daily(dfull, hourly, m5, tz)
            cv = checks.intraday_coverage(dfull, hourly, tz)
            if cv: block["intraday_coverage"] = {"median": round(cv[0], 3), "low": round(cv[1], 3), "high": round(cv[2], 3), "sessions": cv[3],
                                                  "meaning": "share of the consolidated daily volume captured by the hourly bars; divide an intraday total by this to compare with a daily figure"}
            if us:
                res["intraday_vs_daily"] = iv
                intraday_ok = iv[0] != "FAIL"
                res["hourly_completeness"] = checks.hourly_completeness(hourly, tz)
            else:
                # London-listed: Yahoo's intraday volume is known not to reconcile with the daily total, so intraday is never used for these
                res["intraday_vs_daily"] = ("WARN", "London listing: " + iv[1] + (" (intraday volume not used)" if iv[0] == "FAIL" else ""))
                res["intraday_vs_daily"] = ("WARN", res["intraday_vs_daily"][1])
        else:
            res["intraday_vs_daily"] = ("WARN", "no intraday bars to cross-check")
        if etf:
            res["etf_note"] = ("WARN", "ETF: on-screen volume understates trading (creation and redemption happen off screen); treat volume as a weak guide")
        summ = checks.summarise(res)
        block.update({"quality": summ["quality"], "checks": {k: v for k, v in summ.items() if k != "quality"}})

        metrics = {"daily": {"rvol": calc.rvol_daily(dfull), "up_down_volume": calc.updown_volume(dfull),
                             "flow": calc.obv_flow(dfull), "dollar_volume": calc.dollar_volume(dfull)}}
        if us and intraday_ok:
            metrics["intraday"] = {"rvol_so_far": calc.intraday_rvol(m5, tz),
                                   "extremes_4h": calc.extreme_volume(calc.to_4h(hourly, tz)),
                                   "profile_60": calc.volume_profile(hourly, block["price_last"], 60),
                                   "profile_120": calc.volume_profile(hourly, block["price_last"], 120)}
        else:
            metrics["intraday"] = None
            block["intraday_note"] = "not computed: " + ("London-listed, intraday volume not usable" if not us else "intraday cross-check failed")
        block["metrics"] = metrics
        out[sym] = block
        counts[summ["quality"]] += 1
        print(f"   {summ['quality']}", {k: v for k, v in summ['failed'].items()}, flush=True)

    stop = stop_reason(out, len(syms))
    status = {"generated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "registry": reg_src, "registry_updated": reg.get("updated"),
              "market_reference_date": str(ref_date), "london_reference_date": str(uk_date), "symbols": len(syms), "quality_counts": counts,
              "per_symbol": {k: v.get("quality") for k, v in out.items()},
              "problems": {k: {"failed": v["checks"]["failed"], "warnings": v["checks"]["warnings"]} for k, v in out.items() if v["checks"]["failed"]},
              "seconds": round(time.time() - t0)}
    if stop:
        print(f"FAIL: {stop}; publishing nothing (last good volume.json stays live)")
        json.dump(status, open(os.path.join(ROOT, "status_failed.json"), "w"), indent=1)
        sys.exit(1)

    definitions = {
        "rvol": "relative volume = volume divided by a named baseline; the baseline is written next to every figure",
        "intraday_vs_daily": "Yahoo intraday bars cover about 86 to 92 percent of the consolidated daily volume; intraday is only compared with intraday and daily with daily",
        "quality": "OK = every check passed; DEGRADED = a warning (for example ETF volume); BAD = a check failed, do not rely on the figures",
        "flow": "accumulation / distribution slope; the +-0.10 labels are placeholders, untested",
        "volume_profile": "from hourly bars; POC = busiest price; value area = 70 percent of the volume",
    }
    doc = {"schema": 1, "generated_at": status["generated_at"], "registry_updated": reg.get("updated"), "definitions": definitions,
           "run": {k: status[k] for k in ("symbols", "quality_counts", "market_reference_date")}, "symbols": out}
    tmp = os.path.join(ROOT, "volume.json.new")
    json.dump(doc, open(tmp, "w"), separators=(",", ":"), allow_nan=False, default=str)
    os.replace(tmp, os.path.join(ROOT, "volume.json"))
    json.dump(status, open(os.path.join(ROOT, "status.json"), "w"), indent=1)
    print("ok", counts, f"{status['seconds']}s")


if __name__ == "__main__":
    main()
