#!/usr/bin/env python3
"""Cheap-contract test: the small Robinhood account buys 1 contract at $0.50 or less. Suggestions only.

Replays three plans on REAL 1-minute option prices from Massive, but instead of the contract nearest the stock price
it buys the nearest-to-the-money contract of the same weekly expiry and side whose first price at the entry time is
$0.50 or less (and at least $0.05). One contract per trade, so results are in real dollars.

  Sizing (since rules v6, 2026-12-09): each trade buys as many whole contracts as fit in account.trade_dollars ($1,000);
  contracts cost up to account.max_price ($10) each. The bot: up to 5 trades a day, one per ticker, $5,000 a day.

  #2v  Gap and go + with daily trend + SPY moving with it + VIX 22 or under -> hold to 2:50, stop -30%   (history.py signals)
  #5   Gap and go + wrong side of 15m EMA50 + SPY moving against           -> hold to 2:50, stop -30%   (history.py signals)
  #A3  Daybook watchlist pick where all three 15m checks agree            -> hold to 2:50, stop -30%
       (Daybook research.json watchlist_check, since 2026-10-26)

SLIP = what we assume a cheap option costs in spread each way (buy a bit higher, sell a bit lower).

  python cheap_test.py test     # the 2-year test (needs history.py's cached stock candles); writes docs/cheap.json
  python cheap_test.py track    # books each finished day since TRACK_FROM (Yahoo candles + Massive option prices)
"""
import json
import sys
from pathlib import Path
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

import advisor_config as A
import history as H
import tracker as T

import strategy as ST

CFG = ST.load()                  # strategy.json (STRATEGY_FILE=... for a draft)
MAX_PRICE, MIN_PRICE = CFG["account"]["max_price"], CFG["account"]["min_price"]
BOT_PER_DAY, BOT_BUDGET = CFG["account"]["trades_per_day"], CFG["account"]["daily_budget"]
TRADE_DOLLARS = CFG["account"].get("trade_dollars", 1000)   # each trade buys as many whole contracts as fit in this
SLIP = CFG["test"]["slip"]
LATE_MIN = 5                     # the contract must trade within 5 minutes of the signal
OUT = Path(__import__("os").environ.get("CHEAP_OUT", A.HERE / "docs" / "cheap.json"))
PLANS = {pid: {"name": p["name"], "exit": p["exit"]} for pid, p in ST.plans(CFG).items()}

def first_price(sym, day, at):
    b = H.option_bars(sym, day)
    if b is None or b.empty:
        return None, None
    after = b[b.index >= at]
    if after.empty or (after.index[0] - at) > timedelta(minutes=LATE_MIN):
        return None, b
    return float(after["Open"].iloc[0]), b


WHY = {"v": ""}                 # why the last cheap_contract() call found nothing (shown with each skipped signal)


def cheap_contract(t, day, exp, call, spot, at):
    """Nearest-to-the-money strike (at or out of the money) priced MIN..MAX at entry. Prices fall as strikes move
    out of the money, so a binary search finds it in a few requests."""
    listed = H.contracts(t, exp, spot, spot)
    side = "call" if call else "put"
    mine = [c for c in listed or [] if c.get("contract_type") == side]
    if not mine:
        WHY["v"] = "no listed contracts that week"
        return None
    e = max(c["expiration_date"] for c in mine)
    mine = [c for c in mine if c["expiration_date"] == e and ((c["strike_price"] >= spot) if call else (c["strike_price"] <= spot))]
    mine.sort(key=lambda c: abs(c["strike_price"] - spot))           # nearest the money first
    cache = {}

    def px(i):
        if i not in cache:
            sym = mine[i]["ticker"].removeprefix("O:")
            p, b = first_price(sym, day, at)
            cache[i] = (p, sym, b)
        return cache[i]

    lo, hi = 0, len(mine) - 1
    if hi < 0:
        WHY["v"] = "no contracts at or out of the money"
        return None
    # find the first index whose price is <= MAX (ignoring strikes that didn't trade: step outward past them)
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        j = mid
        while j <= hi and px(j)[0] is None:
            j += 1
        if j > hi:
            hi = mid - 1
            continue
        if px(j)[0] <= MAX_PRICE:
            best, hi = j, mid - 1
        else:
            lo = j + 1
    if best is None:
        WHY["v"] = f"no contract at ${MAX_PRICE:.2f} or less traded within {LATE_MIN} minutes of the signal"
        return None
    p, sym, b = px(best)
    if p < MIN_PRICE:
        WHY["v"] = f"cheapest contract under the ${MIN_PRICE:.2f} minimum"
        return None
    return sym, p, b


def run_exit(b, at, ex):
    r = T.real_exit(b, at, ex)
    if not r:
        return None
    entry, exitp = r["entry"] + SLIP, max(r["exit"] - SLIP, 0)
    return {**r, "qty": 1, "cost": round(entry * 100), "pnl": round((exitp - entry) * 100, 2), "ret": round(exitp / entry - 1, 4)}


def size(r, dollars=None):
    """A 1-contract result as whole contracts that fit the per-trade amount (None if one contract costs more)."""
    dollars = dollars or TRADE_DOLLARS
    unit, unit_pnl = r.get("unit_cost") or r["cost"] / (r.get("qty") or 1), r.get("unit_pnl", r["pnl"] / (r.get("qty") or 1))
    ask = round(r["entry"] * 100, 2) if r.get("entry") is not None else unit      # "entry" is the ask, before the spread cost
    qty = int(dollars // ask) if ask else 0
    if qty < 1:
        return None
    return {**r, "qty": qty, "unit_cost": unit, "unit_pnl": unit_pnl, "cost": round(unit * qty), "pnl": round(unit_pnl * qty, 2)}


def gap_signals():
    """history.py's gap-and-go entries, matched against strategy.json's gap plans (not tracker.PLANS)."""
    # CHEAP_FETCH=1 downloads any stock candles that aren't cached yet (a fresh GitHub runner); else cache only
    H.TICKERS = CFG["tickers"]                    # the stocks strategy.json lists (history.py's list by default)
    data = H.load_all(fetch=__import__("os").environ.get("CHEAP_FETCH") == "1")
    gap = ST.gap_plans(CFG)
    saved, T.PLANS = T.PLANS, gap                 # history.signals() matches entries against T.PLANS
    try:
        sigs = H.signals(data)
    finally:
        T.PLANS = saved
    out = []
    for s in sigs:
        for p in gap:
            if p["id"] in s["plans"]:
                out.append({**s, "plan": p["id"]})
    return out


def all3_signals():
    sys.path.insert(0, str(A.DAYBOOK))
    r = json.loads((A.DAYBOOK / "docs" / "research.json").read_text())
    out = []
    for w in r["watchlist_check"]:
        if not w.get("all3_ok") or not w.get("symbol"):
            continue
        sym = w["symbol"]                                   # e.g. NVDA261127P00140000
        k = len(sym) - 15
        exp = datetime.strptime(sym[k:k + 6], "%y%m%d").date()
        strike = int(sym[k + 7:]) / 1000
        h, m = (int(v) for v in w["alert"].split(":"))
        day = date.fromisoformat(w["date"])
        at = pd.Timestamp(datetime(day.year, day.month, day.day, h if h >= 7 else h + 12, m), tz="America/Chicago")
        out.append({"ticker": w["ticker"], "day": day, "call": w["dir"] == "C", "at": at, "spot": strike, "exp": exp,
                    "plan": "A3", "gap": None, "vix": None})
    return out


TRACK_FROM = date(2026, 11, 23)       # paper tracking starts the bot's first day
FORWARD_FROM = H.TEST_TO + timedelta(days=1)   # the backtest carries on the day after the 2-year test ends (Nov 14)
ORDER = list(PLANS)


def stats(r):
    pnl = np.array([x["pnl"] for x in r], float)
    if not len(pnl):
        return {"n": 0}
    eq = np.cumsum(pnl)
    months = pd.Series(pnl, index=pd.to_datetime([x["date"] for x in r]).to_period("M")).groupby(level=0).sum()
    streak = run = 0
    for v in pnl:
        run = run + 1 if v <= 0 else 0
        streak = max(streak, run)
    return {"n": len(r), "win": round(float((pnl > 0).mean()), 3), "avg": round(float(pnl.mean()), 2),
            "total": round(float(pnl.sum()), 2), "avg_cost": round(float(np.mean([x["cost"] for x in r])), 1),
            "worst": round(float(pnl.min()), 2), "best": round(float(pnl.max()), 2),
            "max_drawdown": round(float((np.maximum.accumulate(np.r_[0, eq])[1:] - eq).max()), 2),
            "loss_streak": streak, "months_up": int((months > 0).sum()), "months": int(len(months)),
            "monthly": [{"m": str(k), "total": round(float(v), 2)} for k, v in months.items()],
            "first": r[0]["date"], "last": r[-1]["date"]}


def bot_rows(rows):
    """The trades the bot takes: in priority order (#2v, #5, A3, then entry time, then ticker), up to BOT_PER_DAY a
    day, one per ticker, while the day's total cost stays within BOT_BUDGET. Also flags them with "bot": True."""
    out, days = [], {}
    for x in rows:
        x.pop("bot", None)
    for x in sorted(rows, key=lambda x: (x["date"], ORDER.index(x["plan"]), x["entry_time"], x["ticker"])):
        d = days.setdefault(x["date"], {"n": 0, "cost": 0, "tickers": set()})
        if d["n"] >= BOT_PER_DAY or x["ticker"] in d["tickers"] or d["cost"] + x["cost"] > BOT_BUDGET:
            continue
        d["n"] += 1
        d["cost"] += x["cost"]
        d["tickers"].add(x["ticker"])
        x["bot"] = True
        out.append(x)
    return out


def summarize(rows):
    out = [{"id": pid, "name": p["name"], "exit": p["exit"], **stats(sorted((x for x in rows if x["plan"] == pid),
            key=lambda x: (x["date"], x["entry_time"])))} for pid, p in PLANS.items()]
    out.append({"id": "bot", "name": f"The bot: up to {BOT_PER_DAY} trades a day, ${TRADE_DOLLARS:,} a trade, ${BOT_BUDGET:,} a day, in plan order", **stats(bot_rows(rows))})
    return out


CBARS = A.HERE / "docs" / "cbars"     # 1-minute prices of every booked contract, for the Small account page's charts


def save_cbars(day, sym, b):
    """Adds one contract's 8:30-3:00 CT 1-minute bars to docs/cbars/<day>.json (same layout as tracker's docs/bars)."""
    if b is None or b.empty:
        return
    f = CBARS / f"{day}.json"
    try:
        saved = json.loads(f.read_text())
    except (FileNotFoundError, ValueError):
        saved = {}
    if sym in saved:
        return
    hm = b.index.strftime("%H:%M")
    b = b[(hm >= "08:30") & (hm < "15:00")]
    saved[sym] = {"t": list(b.index.strftime("%H:%M")), **{k: [round(float(v), 2) for v in b[c]] for k, c in
                  (("o", "Open"), ("h", "High"), ("l", "Low"), ("c", "Close"))}, "v": [int(v) for v in b["Volume"]]}
    CBARS.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(saved, separators=(",", ":")))


def save_tracked_bars(paper_rows=()):
    """Bars for every contract the Daybook v2 Calendar tab can chart: this file's paper rows, Daybook's scored
    watchlist picks, Research's 15m signals and the Portfolios trades. A contract Massive has no trades for is
    saved empty, so it isn't asked for again (the chart then says no prices were saved)."""
    want = {(r["date"], r["symbol"]) for r in paper_rows if r.get("symbol")}
    def read(name):
        try:
            return json.loads((A.DAYBOOK / "docs" / name).read_text())
        except (FileNotFoundError, ValueError):
            return {}
    for run in read("status.json").get("runs", []):
        for x in run.get("scorecard") or []:
            if x.get("symbol"):
                want.add((run["time"][:10], x["symbol"]))
    for x in read("research.json").get("shadow", []):
        if x.get("symbol") and x.get("date"):
            want.add((x["date"], x["symbol"]))
    for acct in read("portfolio.json").get("modes", {}).get("forward", {}).get("accounts", {}).values():
        for t in (acct.get("3|20|proxy") or {}).get("trades", []):
            parts = t.get("id", "").split(":")
            if len(parts) == 3:
                want.add((parts[1], parts[2]))
    for f in (A.HERE / "docs" / "backtests").glob("*.json"):              # every saved backtest's trades
        try:
            for r in json.loads(f.read_text()).get("rows", []):
                if r.get("symbol") and r.get("date"):
                    want.add((r["date"], r["symbol"]))
        except ValueError:
            pass
    have = {}
    for f in [*CBARS.glob("*.json"), *(A.HERE / "docs" / "bars").glob("*.json"), *(A.HERE / "docs" / "hbars").glob("*.json")]:
        try:
            have.setdefault(f.stem, set()).update(json.loads(f.read_text()))
        except ValueError:
            pass
    missing = sorted(p for p in want if p[1] not in have.get(p[0], ()) and p[0] <= date.today().isoformat())
    print(f"tracked bars: {len(want)} contracts, {len(missing)} missing", file=sys.stderr)
    for day, sym in missing:
        b = H.option_bars(sym, day)
        if b is None or b.empty:
            f = CBARS / f"{day}.json"
            saved = json.loads(f.read_text()) if f.exists() else {}
            saved.setdefault(sym, {"t": [], "o": [], "h": [], "l": [], "c": [], "v": []})
            CBARS.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(saved, separators=(",", ":")))
        else:
            save_cbars(day, sym, b)


def save_real_bars():
    """Bars for the bot's real contracts (Daybook's docs/live_trades.json), every day each one was held."""
    try:
        trades = json.loads((A.DAYBOOK / "docs" / "live_trades.json").read_text()).get("trades", [])
    except (FileNotFoundError, ValueError):
        return
    for t in trades:
        try:
            exp = date.fromisoformat(t["expiry"])
            sym = f"{t['ticker']}{exp:%y%m%d}{'C' if t['type'] == 'CALL' else 'P'}{int(round(float(t['strike']) * 1000)):08d}"
            d0 = date.fromisoformat(t["date"])
            d1 = date.fromisoformat(t["sell_date"]) if t.get("sell_date") else d0
            d = d0
            while d <= d1 and d <= exp:
                f = CBARS / f"{d}.json"
                have = f.exists() and sym in json.loads(f.read_text())
                if d.weekday() < 5 and not have:
                    save_cbars(d, sym, H.option_bars(sym, d))
                d += timedelta(days=1)
        except Exception as ex:                                  # one bad row never stops the job
            print("real bars:", t.get("ticker"), t.get("date"), type(ex).__name__, file=sys.stderr)


def book(s, rows, skipped, why=None):
    """Books one signal at 1 contract. Each row and each skipped signal carries the rules version ("v")."""
    WHY["v"] = ""
    got = cheap_contract(s["ticker"], s["day"], s["exp"], s["call"], s["spot"], s["at"])
    r = run_exit(got[2], s["at"], PLANS[s["plan"]]["exit"]) if got else None
    if r:
        r = size(r)
        if not r:
            WHY["v"] = f"one contract costs more than the ${TRADE_DOLLARS:,} per trade"
    if not r:
        skipped[s["plan"]] = skipped.get(s["plan"], 0) + 1
        if why is not None:
            why.append({"plan": s["plan"], "date": s["day"].isoformat(), "ticker": s["ticker"], "dir": "CALLS" if s["call"] else "PUTS",
                        "signal_time": f"{s['at']:%H:%M}", "why": WHY["v"] or "no prices to exit on", "v": CFG.get("version")})
        return
    rows.append({"plan": s["plan"], "date": s["day"].isoformat(), "ticker": s["ticker"], "dir": "CALLS" if s["call"] else "PUTS",
                 "symbol": got[0], "stock": round(s["spot"], 2), "signal_time": f"{s['at']:%H:%M}", "v": CFG.get("version"), **r})
    save_cbars(s["day"].isoformat(), got[0], got[2])


def test():
    skip = H.no_trade()                                     # Daybook's no-trade list applies to every plan
    sigs = [s for s in gap_signals() + (all3_signals() if "A3" in PLANS else []) if s["ticker"] not in skip]
    rows, skipped = [], {}
    for i, s in enumerate(sigs):
        book(s, rows, skipped)
        if i % 50 == 0:
            print(f"{i}/{len(sigs)}", file=sys.stderr, flush=True)
    return {"rows": rows, "skipped": skipped, "summary": summarize(rows)}


def track(saved):
    """Paper-book each finished trading day since TRACK_FROM with today's live rules (small_signals.py)."""
    import small_signals as SS
    import scanner as S
    fresh = {"started": TRACK_FROM.isoformat(), "rows": [], "days": [], "skipped": {}, "skipped_list": [], "v": CFG.get("version")}
    live = fresh if "rebook" in sys.argv[1:] else (saved.get("live") or fresh)
    live.setdefault("skipped_list", [])
    done = set(live["days"])
    now = datetime.now(S.CT)
    last = now.date() if now.strftime("%H:%M") >= "15:10" else now.date() - timedelta(days=1)
    d = TRACK_FROM
    while d <= last:
        if d.weekday() < 5 and d.isoformat() not in done:
            c = SS.candidates(d)
            for k in c["candidates"]:
                h, m = (int(v) for v in k["signal_time"].split(":"))
                at = pd.Timestamp(datetime(d.year, d.month, d.day, h, m), tz=S.CT)
                book({"ticker": k["ticker"], "day": d, "call": k["direction"] == "CALLS", "spot": float(k["stock"]),
                      "at": at, "exp": date.fromisoformat(c["weekly_expiry"]), "plan": k["plan"]},
                     live["rows"], live["skipped"], live["skipped_list"])
            live["days"].append(d.isoformat())
            print(d, len(c["candidates"]), "candidates", file=sys.stderr)
        d += timedelta(days=1)
    save_real_bars()
    save_tracked_bars(live["rows"])
    live["summary"] = summarize(live["rows"])
    return live


def forward(saved):
    """The backtest, run forward: history.py's own signal finder on Massive's stock candles, each finished trading day
    since FORWARD_FROM (the day after the 2-year test ends), booked exactly like the 2-year test. Paper (small_signals.py's 8:45 signals) and the bot's real
    trades cover the same days, so the three can be compared signal by signal (ledger.py)."""
    import os
    import scanner as S
    now = datetime.now(S.CT)
    last = now.date() if now.strftime("%H:%M") >= "15:10" else now.date() - timedelta(days=1)
    fw = {"started": FORWARD_FROM.isoformat(), "rows": [], "days": [], "skipped": {}, "skipped_list": [], "v": CFG.get("version")}
    old = saved.get("forward") or {}
    if "rebook" not in sys.argv[1:] and old.get("v") == CFG.get("version") and old.get("started") == FORWARD_FROM.isoformat():
        fw = saved["forward"]                                   # same rules: only new days are booked
    fw.setdefault("skipped_list", [])
    done = set(fw["days"])
    if last.isoformat() in done:
        return fw
    H.TEST_TO = last                                            # history.py stops at its frozen date otherwise
    os.environ["CHEAP_FETCH"] = "1"                              # the newest candles come from Massive
    skip = H.no_trade()
    sigs = [s for s in gap_signals() if s["ticker"] not in skip and FORWARD_FROM <= s["day"] <= last and s["day"].isoformat() not in done]
    for s in sorted(sigs, key=lambda s: (s["day"], s["at"])):
        book(s, fw["rows"], fw["skipped"], fw["skipped_list"])
    d = FORWARD_FROM
    while d <= last:
        if d.weekday() < 5 and d.isoformat() not in done:
            fw["days"].append(d.isoformat())
        d += timedelta(days=1)
    fw["rows"].sort(key=lambda x: (x["date"], x["entry_time"]))
    fw["summary"] = summarize(fw["rows"])
    return fw


def main():
    saved = json.loads(OUT.read_text()) if OUT.exists() else {}
    if "test" in sys.argv[1:] or "test" not in saved:
        saved["test"] = test()
    if "track" in sys.argv[1:]:
        saved["live"] = track(saved)
    if "forward" in sys.argv[1:]:
        saved["forward"] = forward(saved)
    saved.update({"updated": datetime.now().isoformat(timespec="minutes"), "max_price": MAX_PRICE, "slip": SLIP, "trade_dollars": TRADE_DOLLARS,
                  "bot_per_day": BOT_PER_DAY, "bot_budget": BOT_BUDGET,
                  "plans": [{"id": k, "name": v["name"], "exit": v["exit"]} for k, v in PLANS.items()]})
    for k in ("summary", "rows"):
        saved.pop(k, None)                                   # old layout
    OUT.write_text(json.dumps(saved, separators=(",", ":")))
    for s in saved["test"]["summary"]:
        print("test", {k: s.get(k) for k in ("id", "n", "win", "avg", "total", "max_drawdown", "loss_streak")})
    for s in (saved.get("live") or {}).get("summary", []):
        print("live", {k: s.get(k) for k in ("id", "n", "win", "avg", "total")})


if __name__ == "__main__":
    main()
