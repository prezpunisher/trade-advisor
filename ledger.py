#!/usr/bin/env python3
"""Ledger: the bot's trades in all three versions, linked signal by signal, so backtest, paper and live can be compared.

  backtest  cheap.json "forward"  history.py's signal finder on Massive candles, booked like the 2-year test
  paper     cheap.json "live"     the 8:45 signal job (small_signals.py), booked on real option prices
  live      Daybook live_trades   what the bot really bought in Robinhood

A signal's id is date|plan|ticker|direction. Backtest and paper are booked at the rules' per-trade amount (whole
contracts at the ask, strategy.json account.trade_dollars) and re-sized here if compare.json says otherwise; live is
what was really bought. Every signal lists why the versions differ: a signal
only one finder saw, no contract cheap enough, over the daily limit, trading paused, older rules live that day,
a different contract, or a different fill or exit.

  python ledger.py       # writes docs/ledger.json
"""
import json
from datetime import date

import advisor_config as A

HERE = A.HERE
OUT = HERE / "docs" / "ledger.json"
NAME = {"2v": "#2v", "5": "#5", "A3": "All 3"}


def load(p, default):
    try:
        return json.loads(p.read_text())
    except (FileNotFoundError, ValueError):
        return default


def occ(t):
    exp = date.fromisoformat(t["expiry"])
    return f"{t['ticker']}{exp:%y%m%d}{'C' if t['type'] == 'CALL' else 'P'}{int(round(float(t['strike']) * 1000)):08d}"


def version_on(day, versions):
    v = None
    for x in versions:
        if x["from"] <= day:
            v = x
    return v


def sized(r, dollars):
    """A booked row re-sized to `dollars` a trade (whole contracts at the ask, same as cheap_test.size)."""
    import cheap_test as C
    x = C.size(r, dollars) or C.size(r, max(dollars, r["entry"] * 100))     # one contract always fits the cap
    return {"symbol": x["symbol"], "entry": x["entry"], "entry_time": x["entry_time"], "exit": x["exit"], "exit_time": x["exit_time"],
            "why": x["why"], "ret": x["ret"], "qty": x["qty"], "cost": x["cost"], "pnl": x["pnl"],
            "high": x.get("high"), "low": x.get("low"), "signal_time": x.get("signal_time"), "bot": bool(r.get("bot")), "v": r.get("v")}


def build():
    cheap = load(HERE / "docs" / "cheap.json", {})
    cfg = load(HERE / "compare.json", {})
    versions = load(HERE / "versions.json", {"versions": []})["versions"]
    live_trades = load(A.DAYBOOK / "docs" / "live_trades.json", {}).get("trades", [])
    import cheap_test as C                                   # same daily-limit rule the bot uses
    fw, pp = cheap.get("forward") or {"rows": [], "skipped_list": [], "days": []}, cheap.get("live") or {"rows": [], "skipped_list": [], "days": []}
    C.bot_rows(fw["rows"]); C.bot_rows(pp["rows"])          # flags the trades the bot would take, per version
    start = pp.get("started") or "2026-11-23"
    sig = {}

    def slot(d, plan, ticker, dr):
        k = f"{d}|{plan}|{ticker}|{dr}"
        return sig.setdefault(k, {"id": k, "date": d, "plan": plan, "ticker": ticker, "dir": dr, "backtest": None, "paper": None, "live": None,
                                  "skipped": {}, "reasons": []})

    fw = {**fw, "rows": [r for r in fw["rows"] if r["date"] >= start], "skipped_list": [x for x in fw.get("skipped_list", []) if x["date"] >= start],
          "days": [d for d in fw.get("days", []) if d >= start]}          # compared from paper's first day
    for r in fw["rows"]:
        slot(r["date"], r["plan"], r["ticker"], r["dir"])["backtest"] = sized(r, cfg.get("backtest_dollars", 1000))
    for r in pp["rows"]:
        slot(r["date"], r["plan"], r["ticker"], r["dir"])["paper"] = sized(r, cfg.get("paper_dollars", 1000))
    for name, src in (("backtest", fw), ("paper", pp)):
        for x in src.get("skipped_list", []):
            slot(x["date"], x["plan"], x["ticker"], x["dir"])["skipped"][name] = x["why"]
    for t in live_trades:
        if t.get("pnl", "") == "" or t["date"] < start:
            continue
        s = slot(t["date"], t["plan"], t["ticker"], "CALLS" if t["type"] == "CALL" else "PUTS")
        v = version_on(t["date"], versions)
        s["live"] = {"symbol": occ(t), "entry": float(t["buy_price"]), "entry_time": t["buy_time"], "exit": float(t["sell_price"]),
                     "exit_time": t["sell_time"], "sell_date": t.get("sell_date") or t["date"], "why": t["exit"], "qty": int(t.get("qty") or 1),
                     "cost": round(float(t["buy_price"]) * 100 * int(t.get("qty") or 1), 2), "pnl": float(t["pnl"]),
                     "ret": round(float(t["sell_price"]) / float(t["buy_price"]) - 1, 4) if float(t["buy_price"]) else None,
                     "label": f"{t['strike']} {t['type'].lower()} exp {t['expiry']}", "v": v["v"] if v else None}

    cur = versions[-1]["v"] if versions else None
    paused = cfg.get("paused", [])
    fw_days, pp_days = set(fw.get("days", [])), set(pp.get("days", []))
    for s in sig.values():
        b, p, l, why = s["backtest"], s["paper"], s["live"], s["reasons"]
        v = version_on(s["date"], versions)
        s["rules"] = v["v"] if v else None
        if s["plan"] not in C.PLANS:                                # a plan that's off now: the simulations don't follow it
            why.append(f"{NAME.get(s['plan'], s['plan'])} was on in rules v{s['rules']}; it's off now, so the backtest and paper don't track it")
            del s["skipped"]
            continue
        if b is None and s["date"] in fw_days:
            why.append(f"Backtest: {s['skipped']['backtest']}" if "backtest" in s["skipped"] else "The backtest's signal finder didn't flag it (it reads Massive's candles; the 8:45 job reads Yahoo's)")
        if p is None and s["date"] in pp_days:
            why.append(f"Paper: {s['skipped']['paper']}" if "paper" in s["skipped"] else "The 8:45 signal job didn't flag it")
        sim = p or b
        if sim and not sim["bot"]:
            why.append(f"Over the bot's daily limit ({C.BOT_PER_DAY} a day, one per stock, ${C.BOT_BUDGET:,} a day)")
        if l is None and sim and sim["bot"]:
            if p is None and s["date"] in pp_days:
                why.append("Live reads the same 8:45 signal job as paper, so it never saw this signal")
            elif s["date"] < cfg.get("live_started", start):
                why.append("Before the bot's first real trade")
            elif any(x["from"] <= s["date"] <= (x["to"] or "9999") for x in paused):
                why.append(next(x["why"] for x in paused if x["from"] <= s["date"] <= (x["to"] or "9999")))
            elif s["rules"] != cur:
                why.append(f"Live ran rules v{s['rules']} that day ({v['summary'].split(' · ')[1]}), so it skipped this contract")
            else:
                why.append("Not bought live (most likely not enough cash in the account for this contract)")
        if l and sim:
            if l["symbol"] != sim["symbol"]:
                why.append(f"Different contract: live bought {l['symbol']} at ${l['entry']:.2f}, the simulation {sim['symbol']} at ${sim['entry']:.2f}"
                           + (f" (live ran rules v{l['v']})" if l["v"] != cur else " (cash in the account limited the pick)"))
            else:
                d_in, d_out = l["entry"] - sim["entry"], l["exit"] - sim["exit"]
                if abs(d_in) >= 0.01:
                    why.append(f"Live paid ${abs(d_in):.2f} {'more' if d_in > 0 else 'less'} than the simulation")
                if abs(d_out) >= 0.01:
                    why.append(f"Live sold for ${abs(d_out):.2f} {'more' if d_out > 0 else 'less'} ({l['why']} at {l['exit_time']} vs {sim['why']} at {sim['exit_time']})")
        if l and not sim:
            why.append("Live trade with no matching simulated signal")
        del s["skipped"]

    rows = sorted(sig.values(), key=lambda s: (s["date"], s["ticker"]))

    def tot(name, only_bot=True):
        xs = [s[name] for s in rows if s[name] and (name == "live" or not only_bot or s[name]["bot"])]
        n, pnl = len(xs), sum(x["pnl"] for x in xs)
        rets = [x["ret"] for x in xs if x["ret"] is not None]
        return {"n": n, "pnl": round(pnl, 2), "win": round(sum(1 for x in xs if x["pnl"] > 0) / n, 3) if n else None,
                "avg_ret": round(sum(rets) / len(rets), 4) if rets else None, "cost": round(sum(x["cost"] for x in xs), 2)}

    # how much of the simulated result survived real execution, on the signals live actually traded under today's rules
    both = [s for s in rows if s["live"] and s["paper"] and s["live"]["v"] == cur]
    cap = None
    if both:
        lr, pr = sum(s["live"]["ret"] or 0 for s in both) / len(both), sum(s["paper"]["ret"] for s in both) / len(both)
        cap = {"n": len(both), "live_avg_ret": round(lr, 4), "paper_avg_ret": round(pr, 4)}
    out = {"updated": date.today().isoformat(), "from": start, "settings": {k: cfg.get(k) for k in ("backtest_dollars", "paper_dollars", "live_started", "paused")},
           "rules_now": cur, "versions": versions, "days": {"backtest": sorted(fw_days), "paper": sorted(pp_days)},
           "totals": {"backtest": tot("backtest"), "paper": tot("paper"), "live": tot("live")}, "matched": cap, "signals": rows}
    OUT.write_text(json.dumps(out, separators=(",", ":")))
    print("ledger:", len(rows), "signals", {k: (v["n"], v["pnl"]) for k, v in out["totals"].items()})


if __name__ == "__main__":
    build()
