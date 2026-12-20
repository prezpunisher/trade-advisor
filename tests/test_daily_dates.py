"""Massive daily candles land on their trading date under both of its timestamp styles."""
import unittest
import history as H


class DailyDates(unittest.TestCase):
    def test_old_and_new_stamps(self):
        # Fri Dec 4, 2026 at 05:00 UTC (old style), Mon Dec 7 and Fri Dec 11 at 02:00 UTC (new style)
        bars = [{"t": 1796360400000, "o": 1, "h": 1, "l": 1, "c": 1, "v": 1}, {"t": 1796608800000, "o": 2, "h": 2, "l": 2, "c": 2, "v": 1},
                {"t": 1796954400000, "o": 3, "h": 3, "l": 3, "c": 3, "v": 1}]
        d = H.daily_frame(bars)
        self.assertEqual([x.strftime("%a %F") for x in d.index], ["Fri 2026-12-04", "Mon 2026-12-07", "Fri 2026-12-11"])


if __name__ == "__main__":
    unittest.main()
