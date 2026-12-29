import datetime as dt, os, sys, unittest
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import collect as c

ok = {"quality": "OK", "checks": {"failed": {}}}
hourly = {"quality": "BAD", "checks": {"failed": {"intraday_vs_daily": "x"}}}
stale = {"quality": "BAD", "checks": {"failed": {"freshness": "x"}}}
both = {"quality": "BAD", "checks": {"failed": {"freshness": "x", "intraday_vs_daily": "x"}}}
mix = lambda **k: {f"{n}{i}": b for n, (b, q) in k.items() for i in range(q)}


class Gate(unittest.TestCase):
    def test_hourly_only_failures_do_not_block(self):
        self.assertIsNone(c.stop_reason(mix(a=(hourly, 10), b=(ok, 13)), 23))

    def test_core_failures_block(self):
        self.assertIsNotNone(c.stop_reason(mix(a=(stale, 7), b=(ok, 16)), 23))
        self.assertIsNotNone(c.stop_reason(mix(a=(both, 7), b=(ok, 16)), 23))

    def test_mostly_bad_blocks(self):
        self.assertIsNotNone(c.stop_reason(mix(a=(hourly, 14), b=(ok, 9)), 23))

    def test_london_reference(self):
        us = dt.date(2026, 12, 28); f = lambda d: pd.DataFrame({"Close": [1.0]}, index=[pd.Timestamp(d)])
        self.assertEqual(c.uk_reference(f("2026-12-24"), us), dt.date(2026, 12, 24))
        self.assertEqual(c.uk_reference(None, us), us)
        self.assertEqual(c.uk_reference(f("2026-12-10"), us), us)

    def test_unsettled_bar_is_dropped(self):
        h = pd.DataFrame({"Close": [1.0, float("nan")], "Volume": [10, 5]})
        self.assertEqual(len(c.settled(h)), 1)
        self.assertIsNone(c.settled(None))


if __name__ == "__main__":
    unittest.main()
