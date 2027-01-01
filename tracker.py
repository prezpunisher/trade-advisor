#!/usr/bin/env python3
"""Tracker: follows the plans picked out by explore.py on REAL option prices, day by day. Suggestions only: nothing is
pushed or traded.

Each weekday after the close, for every stock explore.py studies, it finds the day's trades for each tracked plan,
picks the contract Daybook would (this week's at-the-money weekly), buys at the first real 1-minute price at entry
time and sells by the plan's exit rules on real 1-minute prices. Next to each trade it keeps what the estimate
(explore.py's model) said, so you can see how far off the estimate is. Days already booked are never rewritten.

  python tracker.py          # books any days not yet booked; writes docs/tracking.json
"""
import json
import sys
import warnings
from datetime import date, datetime, timedelta

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import advisor_config as A
import explore as X

sys.path.insert(0, str(A.DAYBOOK))

OUT = A.HERE / "docs" / "tracking.json"
BACKFILL_DAYS = 7          # Yahoo keeps 1-minute option prices for about a week
RETRY_DAYS = 3             # a day with missing option prices is tried again for this many days

# frozen when tracking started (2026-11-14), so the scoreboard is about the same rules every day
PLANS = [
    {"id": "1", "setup": "Gap and go", "filters": {"Volume": "Volume surge", "Weekly trend": "Against weekly trend"},
     "exit": {"target": 0.50, "stop": None, "cut": "14:50", "lock": None}},
    {"id": "2", "setup": "Gap and go", "filters": {"Daily trend": "With daily trend", "SPY": "SPY moving with it"},
     "exit": {"target": None, "stop": 0.50, "cut": "14:50", "lock": None}},
    {"id": "3", "setup": "Gap and go", "filters": {"Daily trend": "No daily trend", "SPY": "SPY moving against"},
     "exit": {"target": None, "stop": None, "cut": "12:30", "lock": None}},
    # added 2026-11-14 at your request: plan 2's trades, but also selling at +50% if it prints before 2:50
    {"id": "2b", "setup": "Gap and go", "filters": {"Daily trend": "With daily trend", "SPY": "SPY moving with it"},
     "exit": {"target": 0.50, "stop": 0.50, "cut": "14:50", "lock": None}},
    # added 2026-11-14 to lower risk: the same entries with a -30% stop, and every gap-and-go with a -30% stop
    {"id": "1s", "setup": "Gap and go", "filters": {"Volume": "Volume surge", "Weekly trend": "Against weekly trend"},
     "exit": {"target": 0.50, "stop": 0.30, "cut": "14:50", "lock": None}},
    {"id": "2s", "setup": "Gap and go", "filters": {"Daily trend": "With daily trend", "SPY": "SPY moving with it"},
     "exit": {"target": None, "stop": 0.30, "cut": "14:50", "lock": None}},
    {"id": "4", "setup": "Gap and go", "filters": {},
     "exit": {"target": None, "stop": 0.30, "cut": "14:50", "lock": None}},
    # added 2026-11-15: #1s and #2s, skipping days when VIX closed over 22 the day before (2 years of real prices:
    # with-the-trend gap trades lost in fearful markets, in 2025 and 2026)
    {"id": "1v", "setup": "Gap and go", "filters": {"Volume": "Volume surge", "Weekly trend": "Against weekly trend",
                                                     "VIX": ["VIX under 16", "VIX 16–22"]},
     "note": "VIX 22 or under", "exit": {"target": 0.50, "stop": 0.30, "cut": "14:50", "lock": None}},
    {"id": "2v", "setup": "Gap and go", "filters": {"Daily trend": "With daily trend", "SPY": "SPY moving with it",
                                                     "VIX": ["VIX under 16", "VIX 16–22"]},
     "note": "VIX 22 or under", "exit": {"target": None, "stop": 0.30, "cut": "14:50", "lock": None}},
    # added 2026-12-31 at your request: #2v, but a put only when SPY closed under its 50-day average the day before
    # (2 years of real prices: #2v's puts lost in rising markets, e.g. the 10-loss streak of May 13-28, 2026)
    {"id": "2m", "setup": "Gap and go", "filters": {"Daily trend": "With daily trend", "SPY": "SPY moving with it",
                                                     "VIX": ["VIX under 16", "VIX 16–22"]},
     "put_filters": {"SPY 50-day": "SPY under its 50-day average"},
     "note": "VIX 22 or under · puts only with SPY under its 50-day average",
     "exit": {"target": None, "stop": 0.30, "cut": "14:50", "lock": None}},
    # added 2026-11-15 from the 2-year search (#2 there, estimated +24%): checked here on real prices
    {"id": "5", "setup": "Gap and go", "filters": {"15m EMA50": "Wrong side of 15m EMA50", "SPY": "SPY moving against"},
     "exit": {"target": None, "stop": 0.30, "cut": "14:50", "lock": None}},
    # added 2026-11-15 for the small account's later trade: VWAP crosses with the daily trend after 9:30 (every one is
    # booked; the small account takes the day's first)
    {"id": "L", "setup": "VWAP cross", "filters": {"Daily trend": "With daily trend"}, "from": "09:30",
     "note": "after 9:30", "exit": {"target": None, "stop": 0.30, "cut": "14:50", "lock": None}},
]
FIRST_PLANS = ["1", "2", "3", "2b"]       # plans booked before the book remembered which plans it had


def matches(p, setup, tags, at=None):
    """A filter is one label, or a list of labels any of which will do. "put_filters" apply to puts only (a put
    without the tag is skipped). "from" = no entries before that time."""
    ok = lambda fs: all(tags.get(g) in (l if isinstance(l, list) else [l]) for g, l in fs.items())
    return (p["setup"] == setup and ok(p["filters"]) and (tags.get("Direction") != "Puts" or ok(p.get("put_filters", {})))
            and (at is None or at.strftime("%H:%M") >= p.get("from", "00:00")))


def bars_from_file(day, sym):
    try:
        b = json.loads((BARS / f"{day}.json").read_text()).get(sym)
    except FileNotFoundError:
        return None
    if not b:
        return None
    idx = pd.DatetimeIndex([pd.Timestamp(f"{day} {t}", tz="America/Chicago") for t in b["t"]])
    return pd.DataFrame({"Open": b["o"], "High": b["h"], "Low": b["l"], "Close": b["c"], "Volume": b["v"]}, index=idx)


def archived(day, t, call, spot, sym):
    """(symbol, 1-minute bars) from archive/<day>.json.gz: the contract itself, else the same expiry and side
    nearest the stock price. (None, None) when nothing was archived."""
    import gzip
    f = A.HERE / "archive" / f"{day.isoformat()}.json.gz"
    if not f.exists():
        return None, None
    with gzip.open(f, "rt") as fh:
        saved = json.load(fh)
    side = "C" if call else "P"
    pick = sym if sym in saved else None
    if pick is None:
        same = [k for k in saved if k.startswith(t) and k[len(t) + 6] == side and k[len(t):].lstrip("0123456789")[:1] == side
                and (sym is None or k[:len(t) + 6] == sym[:len(t) + 6])]
        if same:
            pick = min(same, key=lambda k: abs(int(k[-8:]) / 1000 - spot))
    if pick is None:
        return None, None
    b = saved[pick]
    idx = pd.DatetimeIndex([pd.Timestamp(f"{day} {x}", tz="America/Chicago") for x in b["t"]])
    return pick, pd.DataFrame({"Open": b["o"], "High": b["h"], "Low": b["l"], "Close": b["c"], "Volume": b["v"]}, index=idx)


def massive(day, t, call, spot, sym):
    """Last resort when Yahoo and the archive have no prices: Massive's 1-minute history, picked the way the
    backtest (history.py) picks: the signal's contract if it traded that day, else the nearest weekly strike that
    did. (None, None) without a Massive key or a contract that traded."""
    import os
    import history as H
    import scanner as S
    if not (os.environ.get("MASSIVE_API_KEY") or H.KEY_FILE.exists()):
        return None, None
    try:
        if sym:
            b = H.option_bars(sym, day)
            if b is not None and not b.empty:
                return sym, b
        exp = day + timedelta(days=S.weekly_dte(day))
        got = H.priced({"ticker": t, "day": day, "call": call, "spot": spot, "exp": exp}, {(t, exp): (spot, spot)})
        return got if got and got[1] is not None else (None, None)
    except Exception as e:                                   # tried again on the next run (RETRY_DAYS)
        print("massive fallback failed:", t, day, type(e).__name__, e, file=sys.stderr)
        return None, None


def add_missing_plans(rows):
    """A plan added later is scored on the trades already booked for the same entry, from the saved prices."""
    have = {(r["plan"], r["date"], r["ticker"], r["dir"]) for r in rows}
    for p in PLANS:
        for r in [r for r in rows if "ret" in r]:
            other = next(q for q in PLANS if q["id"] == r["plan"])
            if (other["setup"] != p["setup"] or other["filters"] != p["filters"]
                    or other.get("put_filters") != p.get("put_filters") or (p["id"], r["date"], r["ticker"], r["dir"]) in have):
                continue
            bars = bars_from_file(r["date"], r["symbol"])
            if bars is None:
                continue
            h, m = (int(v) for v in r["signal"].split(":"))
            real = real_exit(bars, pd.Timestamp(f"{r['date']} {h + 12 if h < 7 else h:02d}:{m:02d}", tz="America/Chicago"), p["exit"])
            if real:
                rows.append({**{k: r[k] for k in ("date", "ticker", "dir", "gap", "stock", "symbol", "option_volume", "signal")},
                             "plan": p["id"], **real, "est_ret": None})
                have.add((p["id"], r["date"], r["ticker"], r["dir"]))


def real_exit(bars, at, ex):
    """Buy at the first 1-minute open from `at`; sell by the plan's rules on real 1-minute prices.
    A target and stop in the same minute counts as the stop. Returns a dict or None (no prices)."""
    b = bars[(bars.index >= at) & (bars.index.strftime("%H:%M") < ex["cut"])]
    if b.empty or b["Open"].iloc[0] <= 0:
        return None
    entry = float(b["Open"].iloc[0])
    qty = max(int(A.TRADE_DOLLARS // (entry * 100)), 1)

    def leg(target):
        for ts, r in b.iterrows():
            if ex["stop"] is not None and r["Low"] <= entry * (1 - ex["stop"]):
                px = min(float(r["Open"]), entry * (1 - ex["stop"]))
                return ts, px, f"Stop −{round(ex['stop'] * 100)}%"
            if target is not None and r["High"] >= entry * (1 + target):
                return ts, max(float(r["Open"]), entry * (1 + target)), f"Target +{round(target * 100)}%"
        ts = b.index[-1]
        return ts, float(b["Close"].iloc[-1]), "Held to 2:50" if ex["cut"] == "14:50" else f"Out by {X_hm(pd.Timestamp('2000-01-01 ' + ex['cut']))}"

    legs = [leg(ex["target"])] + ([leg(ex["target2"])] if "target2" in ex else [])
    px = sum(l[1] for l in legs) / len(legs)
    return {"entry": round(entry, 2), "entry_time": X_hm(b.index[0]), "qty": qty,
            "exit": round(px, 2), "exit_time": X_hm(legs[-1][0]), "why": legs[0][2],
            "high": round(float(b["High"].max()), 2), "low": round(float(b["Low"].min()), 2),
            "cost": round(entry * qty * 100), "ret": round(px / entry - 1, 4), "pnl": round((px - entry) * qty * 100)}


BARS = A.HERE / "docs" / "bars"       # the real 1-minute prices behind each trade, for the page's charts


def save_bars(day, sym, h):
    f = BARS / f"{day.isoformat()}.json"
    try:
        saved = json.loads(f.read_text())
    except FileNotFoundError:
        saved = {}
    if sym in saved:
        return
    saved[sym] = {"t": list(h.index.strftime("%H:%M")), **{k: [round(float(v), 2) for v in h[c]] for k, c in
                  (("o", "Open"), ("h", "High"), ("l", "Low"), ("c", "Close"))}, "v": [int(v) for v in h["Volume"]]}
    BARS.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(saved, separators=(",", ":")))


def backfill_bars(rows):
    """Booked trades whose price chart isn't saved yet: fetch while Yahoo still has the contract."""
    import scanner as S
    import yfinance as yf
    for r in rows:
        if "ret" not in r or not r.get("symbol"):
            continue
        f = BARS / f"{r['date']}.json"
        if f.exists() and r["symbol"] in json.loads(f.read_text()):
            continue
        d = date.fromisoformat(r["date"])
        try:
            h = yf.Ticker(r["symbol"]).history(start=d, end=d + timedelta(days=1), interval="1m")
        except Exception:
            continue
        if not h.empty:
            h.index = h.index.tz_convert(S.CT)
            save_bars(d, r["symbol"], h)


def plan_by_id(pid):
    return next(p for p in PLANS if p["id"] == pid)


def base_plan(p):
    """The plan p only narrows with put_filters (same setup, filters, start time and exit; #2m -> #2v), else None."""
    if not p.get("put_filters"):
        return None
    return next((q for q in PLANS if q["id"] != p["id"] and not q.get("put_filters") and q["setup"] == p["setup"]
                 and q["filters"] == p["filters"] and q["exit"] == p["exit"] and q.get("from") == p.get("from")), None)


def derive_rows(rows, p, base, days, spy50):
    """p's rows on `days`, copied from base's booked rows: the same trades, minus the puts p's put_filters skip.
    Re-running old days instead would use today's stock list and candles, and pick up trades base never had."""
    out = []
    for r in rows:
        if r["plan"] != base["id"] or r["date"] not in days:
            continue
        tags = {"SPY 50-day": spy50(date.fromisoformat(r["date"]))}
        if r["dir"] == "CALLS" or all(tags.get(g) in (l if isinstance(l, list) else [l]) for g, l in p["put_filters"].items()):
            out.append({**r, "plan": p["id"]})
    return out


def spy_50day():
    """explore.spy_50day on SPY's daily closes as traded (not dividend-adjusted, the same closes as history.py's
    Massive candles), or None when Yahoo fails (then #2m takes no puts that run)."""
    try:
        import yfinance as yf
        d = yf.Ticker("SPY").history(period="1y", interval="1d", auto_adjust=False).dropna()
        return X.spy_50day(d["Close"]) if len(d) > 50 else None
    except Exception as e:
        print("SPY daily candles failed:", type(e).__name__, e, file=sys.stderr)
        return None


def X_hm(ts):
    return ts.strftime("%-I:%M")


def day_trades(day, data, spy, vixc, only=None, spy50=None):
    """Every tracked plan's trades on `day`, scored on real option prices. spy50 = explore.spy_50day(SPY closes)."""
    import scanner as S
    import strategy_15m as M
    b5, daily = data
    out = []
    for t in sorted(b5):
        if t not in daily:
            continue
        x, x15, ctx = X.day_frame(b5[t]), X.fifteen(b5[t]), X.daily_context(daily[t])
        if day not in ctx.index or not (x.index.date == day).any():
            continue
        c = ctx.loc[day]
        if any(pd.isna(c[k]) for k in ("rv", "prev_close", "atr")):
            continue
        opens = {d.date(): float(o) for d, o in daily[t]["Open"].items()}
        if day not in opens:
            continue
        gap = opens[day] / float(c["prev_close"]) - 1
        v = next((vixc[d] for d in sorted(vixc, reverse=True) if d < day), 19.0)
        for setup, call, at in X.entries(t, x, x15, day, gap):
            prev_bar = at - timedelta(minutes=5)
            if prev_bar not in x.index:
                continue
            row = x.loc[prev_bar]
            done15 = x15[x15.index + timedelta(minutes=15) <= at]
            sp = spy.loc[prev_bar] if spy is not None and prev_bar in spy.index else None
            tags = X.tags(call, row, done15.iloc[-1] if len(done15) else None, c, sp, gap, v, at)
            tags["SPY 50-day"] = spy50(day) if spy50 else None
            plans = [p for p in PLANS if matches(p, setup, tags, at) and (only is None or p["id"] in only)]
            if not plans:
                continue
            spot = float(row["Close"])
            sym, vol = M.pick_contract(t, call, day, spot)
            bars = bars_from_file(day.isoformat(), sym) if sym else None
            if sym and bars is None:
                try:
                    import yfinance as yf
                    h = yf.Ticker(sym).history(start=day, end=day + timedelta(days=1), interval="1m")
                    if not h.empty:
                        h.index = h.index.tz_convert(S.CT)
                        bars = h
                        save_bars(day, sym, h)
                except Exception:
                    bars = None
            if bars is None:                        # Yahoo dropped it: use the archived near-the-money prices
                sym, bars = archived(day, t, call, spot, sym)
                if bars is None:                    # nothing archived either: Massive's history
                    sym, bars = massive(day, t, call, spot, sym)
                if bars is not None:
                    save_bars(day, sym, bars)
            est_path = X.path(call, spot, max(float(c["rv"]) * 1.1, 0.25), S.weekly_dte(day), at,
                              x[(x.index >= at) & (x.index.date == day)])
            for p in plans:
                real = real_exit(bars, at, p["exit"]) if bars is not None else None
                est = None
                if est_path is not None:
                    est = round(float(X.outcome(est_path[0], est_path[1], est_path[2], [p["exit"]])[0]), 4)
                out.append({"plan": p["id"], "date": day.isoformat(), "ticker": t, "dir": "CALLS" if call else "PUTS",
                            "gap": round(gap * 100, 2), "stock": round(spot, 2), "symbol": sym, "option_volume": vol,
                            "signal": X_hm(at), **(real or {"no_data": True}), "est_ret": est})
    return out


def pick(x):
    return {"ticker": x["ticker"], "date": x["date"], "dir": x["dir"], "per": round(x["ret"] * A.TRADE_DOLLARS)}


def summary(rows, skip=()):
    """Per plan, on real prices and on the estimate for the same trades. Results are per $1,000 traded, so a
    contract that costs more than $1,000 doesn't count bigger. Stocks on the no-trade list are left out (their
    booked rows stay in the book, so taking a stock off the list brings them back)."""
    rows = [x for x in rows if x["ticker"] not in skip]
    s = {}
    for p in PLANS:
        r = [x for x in rows if x["plan"] == p["id"] and "ret" in x]
        real = np.array([x["ret"] for x in r], float) * A.TRADE_DOLLARS
        est = np.array([x["est_ret"] for x in r if x.get("est_ret") is not None], float) * A.TRADE_DOLLARS
        s[p["id"]] = {"n": len(r), "days": len({x["date"] for x in r}),
                      "win": round(float((real > 0).mean()), 3) if len(r) else None,
                      "avg": round(float(real.mean()), 1) if len(r) else None,
                      "total": round(float(real.sum())) if len(r) else 0,
                      "est_avg": round(float(est.mean()), 1) if len(est) and len(est) == len(r) else None,
                      "missing": sum(1 for x in rows if x["plan"] == p["id"] and x.get("no_data")),
                      **({"best": pick(max(r, key=lambda x: x["ret"])), "worst": pick(min(r, key=lambda x: x["ret"]))} if r else {})}
    return s


def clock24(hm):
    h, m = (int(v) for v in hm.split(":"))
    return (h + 12 if h < 7 else h) * 60 + m


def small_account(rows, skip=()):
    """Each day: one gap-and-go at 8:45 (#2v's if there is one, else the cheapest option) and the first #L alert
    (another stock), $1,000 each. Same rule as later.py's 2-year test."""
    real = [r for r in rows if "ret" in r and r["ticker"] not in skip]
    v2 = {(r["date"], r["ticker"], r["dir"]) for r in real if r["plan"] == "2v"}
    picks = []
    for d in sorted({r["date"] for r in real}):
        gap = [r for r in real if r["date"] == d and r["plan"] == "4"]
        first = min(gap, key=lambda r: ((d, r["ticker"], r["dir"]) not in v2, r["entry"])) if gap else None
        if first:
            picks.append({**first, "slot": "8:45", "picked": "plan #2v" if (d, first["ticker"], first["dir"]) in v2 else "cheapest option"})
        late = sorted((r for r in real if r["date"] == d and r["plan"] == "L" and not (first and r["ticker"] == first["ticker"])),
                      key=lambda r: (clock24(r["signal"]), r["ticker"]))
        if late:
            picks.append({**late[0], "slot": "later", "picked": "first VWAP cross with the trend"})
    pnl = np.array([p["ret"] for p in picks]) * A.TRADE_DOLLARS
    return {"n": len(picks), "days": len({p["date"] for p in picks}),
            "avg": round(float(pnl.mean()), 1) if len(pnl) else None,
            "win": round(float((pnl > 0).mean()), 3) if len(pnl) else None,
            "total": round(float(pnl.sum())), "picks": picks[::-1]}


def trading_days(start, end):
    d, out = start, []
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def main():
    import scanner as S
    import strategy_15m as M
    try:
        book = json.loads(OUT.read_text())
    except FileNotFoundError:
        book = {"started": "2026-11-14", "rows": [], "days": {}}
    now = datetime.now(S.CT)
    last = now.date() if now.strftime("%H:%M") >= "15:15" else now.date() - timedelta(days=1)
    todo = []
    for d in trading_days(last - timedelta(days=BACKFILL_DAYS + 3), last):
        st = book["days"].get(d.isoformat())
        if st == "booked":
            continue
        if st and st.startswith("retry") and (last - d).days > RETRY_DAYS:
            continue
        todo.append(d)
    tickers, skip = X.universe()
    added = [p["id"] for p in PLANS if p["id"] not in book.get("plan_ids", FIRST_PLANS)]
    earlier = sorted(d for d in book["days"] if date.fromisoformat(d) not in todo)
    waiting = set()
    if todo or (added and earlier):
        b5 = M.candles(tickers + ["SPY"], "60d", "5m")
        daily = M.candles(tickers, "2y", "1d")
        vix = M.candles(["^VIX"], "1y", "1d").get("^VIX")
        vixc = {d.date(): float(v) for d, v in vix["Close"].items()} if vix is not None else {}
        spy = X.day_frame(b5["SPY"]) if "SPY" in b5 else None
        spy50 = spy_50day()
        for d in todo:
            if not any((df.index.date == d).any() for df in b5.values()):
                continue                                         # market closed
            rows = [r for r in day_trades(d, (b5, daily), spy, vixc, spy50=spy50) if r["ticker"] not in skip]
            book["rows"] = [r for r in book["rows"] if r["date"] != d.isoformat()] + rows
            book["days"][d.isoformat()] = "retry" if any(r.get("no_data") for r in rows) else "booked"
        derived = {pid: base_plan(plan_by_id(pid)) for pid in added}
        derived = {pid: b for pid, b in derived.items() if b is not None and b["id"] not in added}
        fresh = set(added) - set(derived)
        for d in earlier if fresh else []:               # a new plan is booked on the days already booked
            rows = [r for r in day_trades(date.fromisoformat(d), (b5, daily), spy, vixc, only=fresh, spy50=spy50)
                    if r["ticker"] not in skip]
            book["rows"] += rows
        if spy50 is None:                                # can't tell which puts to keep: try again next run
            waiting |= set(derived)
        else:
            for pid, b in derived.items():                # a narrower copy of a plan: its booked trades, minus puts
                book["rows"] += derive_rows(book["rows"], plan_by_id(pid), b, set(earlier), spy50)
    book["plan_ids"] = [p["id"] for p in PLANS if p["id"] not in waiting]
    book["rows"].sort(key=lambda r: (r["date"], r["signal"], r["ticker"], r["plan"]))
    book["plans"] = PLANS
    backfill_bars(book["rows"])
    add_missing_plans(book["rows"])
    book["rows"].sort(key=lambda r: (r["date"], r["signal"], r["ticker"], r["plan"]))
    book["summary"] = summary(book["rows"], skip)
    book["no_trade"] = sorted(skip)
    book["small"] = small_account(book["rows"], skip)
    book["updated"] = datetime.now().astimezone().isoformat(timespec="minutes")
    OUT.write_text(json.dumps(book, indent=1, default=str))
    print("tracker:", {k: (v["n"], v["avg"], v["est_avg"]) for k, v in book["summary"].items()},
          "days:", {k: v for k, v in sorted(book["days"].items())[-8:]})


if __name__ == "__main__":
    main()
