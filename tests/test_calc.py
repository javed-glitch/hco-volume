import os, sys, unittest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from volume_lib import calc, checks

TZ = "America/New_York"


def daily_frame(closes, vols):
    idx = pd.bdate_range("2026-01-05", periods=len(closes), tz=TZ)
    c = np.array(closes, float)
    return pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": np.array(vols, float)}, index=idx)


class TestDaily(unittest.TestCase):
    def test_rvol_1d_doubles(self):
        d = daily_frame([100] * 30, [100] * 29 + [200])
        r = calc.rvol_daily(d)
        self.assertAlmostEqual(r["rvol_1d"], 2.0)
        self.assertAlmostEqual(r["rvol_5d"], (100 * 4 + 200) / 5 / 100)

    def test_rvol_needs_history(self):
        self.assertIsNone(calc.rvol_daily(daily_frame([100] * 10, [100] * 10))["rvol_1d"])

    def test_updown_ratio(self):
        closes = [100 + (i % 2) for i in range(30)]          # alternates down, up
        vols = [100 if i % 2 else 50 for i in range(30)]     # up days 100, down days 50
        r = calc.updown_volume(daily_frame(closes, vols))
        self.assertAlmostEqual(r["ratio"], 2.0, places=1)

    def test_obv_flow_signs(self):
        up = calc.obv_flow(daily_frame(list(range(100, 130)), [1000] * 30))
        dn = calc.obv_flow(daily_frame(list(range(130, 100, -1)), [1000] * 30))
        self.assertGreater(up["flow"], 0.9); self.assertEqual(up["label"], "ACCUMULATION")
        self.assertLess(dn["flow"], -0.9); self.assertEqual(dn["label"], "DISTRIBUTION")

    def test_obv_flat_is_neutral(self):
        r = calc.obv_flow(daily_frame([100] * 30, [1000] * 30))
        self.assertEqual(r["label"], "NEUTRAL")

    def test_dollar_volume(self):
        r = calc.dollar_volume(daily_frame([10] * 25, [100] * 25))
        self.assertAlmostEqual(r["avg_dollar_volume"], 1000.0)


def m5_frame(sessions, first_day_vol, last_day_vol, bars_last=78):
    rows, idx = [], []
    days = pd.bdate_range("2026-11-02", periods=sessions)
    for k, d in enumerate(days):
        n = bars_last if k == sessions - 1 else 78
        t0 = pd.Timestamp(d.date().isoformat() + " 09:30", tz=TZ)
        for j in range(n):
            idx.append(t0 + pd.Timedelta(minutes=5 * j))
            rows.append(last_day_vol if k == sessions - 1 else first_day_vol)
    v = np.array(rows, float)
    return pd.DataFrame({"Open": 100.0, "High": 100.5, "Low": 99.5, "Close": 100.0, "Volume": v}, index=pd.DatetimeIndex(idx))


class TestIntraday(unittest.TestCase):
    def test_rvol_so_far(self):
        m = m5_frame(10, 10, 20, bars_last=30)             # latest session is 30 bars in, volume 20 per bar against 10
        r = calc.intraday_rvol(m, TZ)
        self.assertAlmostEqual(r["rvol"], 2.0)
        self.assertFalse(r["complete"])

    def test_rvol_needs_history(self):
        self.assertIsNone(calc.intraday_rvol(m5_frame(4, 10, 10), TZ)["rvol"])

    def test_4h_blocks(self):
        idx = []
        for d in pd.bdate_range("2026-11-02", periods=2):
            for h in range(7):
                idx.append(pd.Timestamp(d.date().isoformat() + " 09:30", tz=TZ) + pd.Timedelta(hours=h))
        h = pd.DataFrame({"Open": 1.0, "High": 2.0, "Low": 0.5, "Close": 1.5, "Volume": 10.0}, index=pd.DatetimeIndex(idx))
        b = calc.to_4h(h, TZ)
        self.assertEqual(len(b), 4)
        self.assertEqual(list(b["Volume"]), [40.0, 30.0, 40.0, 30.0])

    def test_extreme_spike(self):
        n = 60
        c = np.linspace(100, 90, n); low = c - 0.5; high = c + 0.5
        vol = np.full(n, 100.0); vol[-1] = 300.0            # the lowest bar is the last one, on 3x volume
        b = pd.DataFrame({"ts": pd.date_range("2026-11-01", periods=n, freq="4h"), "Open": c, "High": high, "Low": low, "Close": high, "Volume": vol})
        r = calc.extreme_volume(b)
        self.assertAlmostEqual(r["low"]["spike"], 3.0)
        self.assertAlmostEqual(r["low"]["close_in_range"], 1.0)

    def test_profile_poc(self):
        idx = pd.date_range("2026-10-01 09:30", periods=200, freq="h")
        price = np.where(np.arange(200) % 10 < 8, 100.0, 110.0)         # 80 percent of bars near 100
        h = pd.DataFrame({"Open": price, "High": price, "Low": price, "Close": price, "Volume": 100.0}, index=idx)
        p = calc.volume_profile(h, 105.0, sessions=60)
        self.assertAlmostEqual(p["poc"], 100.0, delta=1.0)
        self.assertLessEqual(p["val"], p["poc"]); self.assertGreaterEqual(p["vah"], p["poc"])


class TestChecks(unittest.TestCase):
    def test_freshness(self):
        d = daily_frame([100] * 30, [1] * 30)
        last = d.index[-1].date()
        self.assertEqual(checks.freshness(d, last)[0], "OK")
        self.assertEqual(checks.freshness(d, (d.index[-1] + pd.offsets.BDay(5)).date())[0], "FAIL")

    def test_split_suspect(self):
        c = [100] * 40 + [50] + [50] * 5
        self.assertEqual(checks.split_suspect(daily_frame(c, [1] * len(c)))[0], "WARN")

    def test_outlier(self):
        self.assertEqual(checks.outlier_volume(daily_frame([100] * 30, [100] * 29 + [5000]))[0], "WARN")
        self.assertEqual(checks.outlier_volume(daily_frame([100] * 30, [100] * 30))[0], "OK")

    def test_intraday_vs_daily_pass_and_fail(self):
        days = pd.bdate_range("2026-11-02", periods=15)
        daily = pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": 1.0, "Volume": 1000.0}, index=days.tz_localize(TZ))

        def intraday(total_per_day):
            idx, vol = [], []
            for d in days:
                t0 = pd.Timestamp(d.date().isoformat() + " 09:30", tz=TZ)
                for j in range(78):
                    idx.append(t0 + pd.Timedelta(minutes=5 * j)); vol.append(total_per_day / 78)
            return pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": 1.0, "Volume": vol}, index=pd.DatetimeIndex(idx))

        def hourly_from(m):
            return m.resample("h", origin="start").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()

        good = intraday(900.0)     # 0.90 of daily
        bad = intraday(3500.0)     # 3.5x daily, the London ETF problem
        self.assertEqual(checks.intraday_vs_daily(daily, hourly_from(good), good, TZ)[0], "OK")
        self.assertEqual(checks.intraday_vs_daily(daily, hourly_from(bad), bad, TZ)[0], "FAIL")

    def test_summarise(self):
        s = checks.summarise({"a": ("OK", ""), "b": ("WARN", "x")})
        self.assertEqual(s["quality"], "DEGRADED")
        self.assertEqual(checks.summarise({"a": ("FAIL", "x")})["quality"], "BAD")


if __name__ == "__main__":
    unittest.main()
