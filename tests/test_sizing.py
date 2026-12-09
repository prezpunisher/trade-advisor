"""Each trade buys as many whole contracts as fit in the per-trade amount, priced at the ask."""
import unittest
import cheap_test as C


class Sizing(unittest.TestCase):
    def row(self, ask, exit_):
        entry = ask + C.SLIP
        return {"entry": ask, "exit": exit_, "qty": 1, "cost": round(entry * 100), "pnl": round((max(exit_ - C.SLIP, 0) - entry) * 100, 2)}

    def test_cheap_contract_buys_many(self):
        x = C.size(self.row(1.37, 2.77), 1000)                 # like the WMT call on Nov 2, 2026: 7 contracts
        self.assertEqual(x["qty"], 7)
        self.assertLessEqual(1.37 * 100 * x["qty"], 1000)
        self.assertEqual(x["pnl"], round(x["unit_pnl"] * 7, 2))

    def test_ten_dollar_contract_is_one(self):
        self.assertEqual(C.size(self.row(10.00, 11.00), 1000)["qty"], 1)

    def test_too_expensive_is_none(self):
        self.assertIsNone(C.size(self.row(10.50, 11.00), 1000))

    def test_resizing_a_sized_row_is_stable(self):
        x = C.size(self.row(0.18, 0.20), 1000)
        self.assertEqual(x["qty"], 55)                          # $990 at the ask
        self.assertEqual(C.size(x, 1000)["qty"], 55)
        self.assertEqual(C.size(x, 500)["qty"], 27)


if __name__ == "__main__":
    unittest.main()
