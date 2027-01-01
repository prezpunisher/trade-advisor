import sys
import unittest
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import explore as X
import tracker as T


class SpyFiftyDay(unittest.TestCase):
    def closes(self, values, start="2026-01-01"):
        return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)

    def test_uses_the_close_before_the_day(self):
        c = self.closes([100.0] * 60 + [90.0])          # the 61st close drops under the average
        at = X.spy_50day(c)
        days = [d.date() for d in c.index]
        self.assertEqual(at(days[60]), "SPY over its 50-day average")     # known at that open: the 60th close
        self.assertEqual(at(date(2026, 12, 31)), "SPY under its 50-day average")

    def test_none_without_50_closes(self):
        c = self.closes([100.0] * 60)
        self.assertIsNone(X.spy_50day(c)(c.index[49].date()))
        self.assertIsNotNone(X.spy_50day(c)(c.index[50].date()))


class PutFilters(unittest.TestCase):
    plan = next(p for p in T.PLANS if p["id"] == "2m")
    base = {"Daily trend": "With daily trend", "SPY": "SPY moving with it", "VIX": "VIX 16–22"}

    def test_calls_ignore_the_put_filter(self):
        for s50 in ("SPY over its 50-day average", "SPY under its 50-day average", None):
            self.assertTrue(T.matches(self.plan, "Gap and go", {**self.base, "Direction": "Calls", "SPY 50-day": s50}))

    def test_puts_need_spy_under_its_average(self):
        put = {**self.base, "Direction": "Puts"}
        self.assertTrue(T.matches(self.plan, "Gap and go", {**put, "SPY 50-day": "SPY under its 50-day average"}))
        self.assertFalse(T.matches(self.plan, "Gap and go", {**put, "SPY 50-day": "SPY over its 50-day average"}))
        self.assertFalse(T.matches(self.plan, "Gap and go", put))

    def test_2v_is_unchanged(self):
        p = next(p for p in T.PLANS if p["id"] == "2v")
        for d in ("Calls", "Puts"):
            self.assertTrue(T.matches(p, "Gap and go", {**self.base, "Direction": d, "SPY 50-day": "SPY over its 50-day average"}))


class DerivedRows(unittest.TestCase):
    def test_2m_narrows_2v(self):
        self.assertEqual(T.base_plan(T.plan_by_id("2m"))["id"], "2v")
        self.assertIsNone(T.base_plan(T.plan_by_id("2v")))
        self.assertIsNone(T.base_plan(T.plan_by_id("2s")))

    def test_copies_base_trades_minus_skipped_puts(self):
        rows = [{"plan": "2v", "date": "2026-12-04", "ticker": "MSFT", "dir": "PUTS", "ret": 0.3},
                {"plan": "2v", "date": "2026-12-29", "ticker": "NET", "dir": "PUTS", "ret": -0.2},
                {"plan": "2v", "date": "2026-12-29", "ticker": "CRWD", "dir": "CALLS", "ret": -0.3},
                {"plan": "2v", "date": "2027-01-04", "ticker": "IBM", "dir": "CALLS", "ret": 0.1},
                {"plan": "5", "date": "2026-12-04", "ticker": "KO", "dir": "PUTS", "ret": 0.1}]
        over = {"2026-12-29"}
        s50 = lambda d: "SPY over its 50-day average" if d.isoformat() in over else "SPY under its 50-day average"
        got = T.derive_rows(rows, T.plan_by_id("2m"), T.plan_by_id("2v"), {"2026-12-04", "2026-12-29"}, s50)
        self.assertEqual([(r["plan"], r["ticker"]) for r in got], [("2m", "MSFT"), ("2m", "CRWD")])
        self.assertEqual(rows[0]["plan"], "2v")                 # the base plan's rows are left alone


if __name__ == "__main__":
    unittest.main()
