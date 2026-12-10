#!/usr/bin/env python3
"""#2z, watch only: which of the bot's paper (and run-forward backtest) trades two extra filters would have skipped.
Reads docs/cheap.json after cheap_test.py has booked the day and writes docs/z2.json. It never changes strategy.json,
the 8:45 signals, cheap.json or the bot, and never trades.

  news   skip when Massive's news sentiment for the stock since the prior close is against the trade
  range  skip when the 8:30-8:45 CT range is under 0.242 of the stock's 14-day average daily range (ATR)

Same rules as the 2-year study (through 2026-12-07); only days after it count here. News counts only if published by
13:45 UTC (8:45 CT in summer, 7:45 in winter), as in the study. "conf" is the same trade bought only after the option's
price is up 15% at a one-minute close by 9:15: a lower-risk version, watched next to it.

  python z2.py            # scores new trades
  python z2.py check F    # reruns the filters on a saved study file (2z.json) and reports any decision that differs
"""
import json
import sys
from datetime import date, datetime, timedelta, timezone

import pandas as pd

import advisor_config as A
import cheap_test as C
import history as H

OUT = A.HERE / "docs" / "z2.json"
FROM = "2026-12-08"                 # the first day the study had not seen: the paper scoreboard starts here
RANGE_MIN, CONF_UP, CONF_MIN = 0.242, 0.15, 30


def fetched(path, params):
    r = H.get(path, params)
    if r is None or r.get("denied"):
        raise RuntimeError(f"Massive had no data for {path}")
    return r["results"]


def facts(ticker, day):
    """(opening range as a share of ATR, news score, articles behind it) as known before the 8:45 entry."""
    bars = f"/v2/aggs/ticker/{ticker}/range/1"
    q = {"adjusted": "true", "sort": "asc", "limit": 50000}
    d = H.frame(fetched(f"{bars}/day/{day - timedelta(days=45)}/{day - timedelta(days=1)}", q), "America/New_York")
    if len(d) < 15:
        raise RuntimeError(f"only {len(d)} daily candles for {ticker}")
    prior, d = d.index[-1].date(), d.iloc[-15:]
    pc = d["Close"].shift()
    atr = pd.concat([d["High"] - d["Low"], (d["High"] - pc).abs(), (d["Low"] - pc).abs()], axis=1).max(axis=1).iloc[1:].mean()
    m = H.frame(fetched(f"{bars}/minute/{day}/{day}", q), "America/Chicago")
    hm = m.index.strftime("%H:%M")
    o = m[(hm >= "08:30") & (hm < "08:45")]
    if o.empty:
        raise RuntimeError(f"no opening candles for {ticker} {day}")
    news = fetched("/v2/reference/news", {"ticker": ticker, "published_utc.gte": f"{day - timedelta(days=4)}T00:00:00Z",
                                         "published_utc.lte": f"{day}T13:45:00Z", "limit": 100})
    tags = []
    for n in news:
        if n["published_utc"] < f"{prior}T20:00:00Z":
            continue
        s = next((x.get("sentiment") for x in n.get("insights") or [] if x.get("ticker") == ticker), None)
        tags.append(({"positive": 1, "negative": -1}.get(s, 0), n.get("title") or ""))
    return round(float((o["High"].max() - o["Low"].min()) / atr), 3), sum(t for t, _ in tags), tags


def filters(ticker, day, call):
    rng, sent, tags = facts(ticker, day)
    drop = (["news"] if sent * (1 if call else -1) < 0 else []) + (["range"] if rng < RANGE_MIN else [])
    out = {"drop": drop, "or": rng, "sent": sent, "articles": len(tags)}
    if "news" in drop:
        out["news"] = [t for s, t in tags if s * sent > 0][:2]
    return out


def confirmed(r):
    """The same contract, bought the minute after it closes a minute up 15% (by 9:15). None if it never does."""
    day = date.fromisoformat(r["date"])
    b = H.option_bars(r["symbol"], day)
    at = pd.Timestamp(f"{r['date']} {r['signal_time']}", tz="America/Chicago")
    a = b[b.index >= at]
    if a.empty:
        return None
    base = float(a["Open"].iloc[0])
    up = a[(a.index <= at + timedelta(minutes=CONF_MIN)) & (a["Close"] >= base * (1 + CONF_UP))]
    if up.empty:
        return None
    x = C.run_exit(b, up.index[0] + timedelta(minutes=1), C.PLANS[r["plan"]]["exit"])
    x = C.size(x) if x else None
    return x and {k: x[k] for k in ("entry", "entry_time", "exit", "exit_time", "why", "qty", "ret", "pnl")}


KEEP = ("plan", "date", "ticker", "dir", "symbol", "entry", "entry_time", "qty", "exit", "exit_time", "why", "high", "low", "ret", "pnl")


def build():
    cheap = json.loads((A.HERE / "docs" / "cheap.json").read_text())
    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    known = {(r["src"], r["date"], r["plan"], r["ticker"], r["dir"]): r for r in old.get("rows", [])}
    rows, pending = [], []
    for src, part in (("paper", "live"), ("backtest", "forward")):
        part = cheap.get(part) or {"rows": []}
        C.bot_rows(part["rows"])                                # flags the trades the bot would take (up to 5 a day)
        for r in part["rows"]:
            if r["date"] < FROM or not r.get("bot"):
                continue
            row = {"src": src, **{k: r.get(k) for k in KEEP}}
            was = known.get((src, r["date"], r["plan"], r["ticker"], r["dir"]))
            if was:                                             # a decision, once made, is never remade
                rows.append({**row, **{k: was[k] for k in ("drop", "or", "sent", "articles", "news", "conf", "scored") if k in was}})
                continue
            try:
                row.update(filters(r["ticker"], date.fromisoformat(r["date"]), r["dir"] == "CALLS"))
                row["conf"] = confirmed(r)
            except Exception as e:                              # scored on the next run instead; never guessed
                pending.append({"src": src, "date": r["date"], "ticker": r["ticker"], "why": str(e)[:120]})
                print("z2 pending:", pending[-1], file=sys.stderr)
                continue
            rows.append({**row, "scored": datetime.now(timezone.utc).strftime("%FT%TZ")})
    days = sorted(d for d in (cheap.get("live") or {}).get("days", []) if d >= FROM)
    OUT.write_text(json.dumps({"updated": datetime.now(timezone.utc).strftime("%FT%TZ"), "from": FROM, "range_min": RANGE_MIN,
                               "days": days, "pending": pending, "rows": rows}, separators=(",", ":")))
    print("z2:", len(days), "paper days,", len(rows), "trades,", sum(bool(r["drop"]) for r in rows), "dropped,", len(pending), "pending")


def check(path, n=60):
    rows = json.load(open(path))["rows"]
    rows = rows[::max(1, len(rows) // n)]
    bad = 0
    for r in rows:
        f = filters(r["ticker"], date.fromisoformat(r["date"]), r["dir"] == "CALLS")
        if f["drop"] != r["drop"]:
            bad += 1
            print("differs", r["date"], r["ticker"], r["drop"], r["or"], "now", f["drop"], f["or"])
    print(len(rows), "checked,", bad, "differ")


if __name__ == "__main__":
    check(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 60) if sys.argv[1:2] == ["check"] else build()
