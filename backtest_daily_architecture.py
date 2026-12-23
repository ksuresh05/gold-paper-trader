"""
backtest_daily_architecture.py -- does the EMA7/15/150 architecture work at all?

WHY DAILY

Everything so far ran on ~13,760 hourly bars covering 2.4 years: one bull run and
one sharp fall. About 21 variant-runs were executed on that sample. At roughly a
1-in-10 chance of a worthless variant looking profitable, two spurious winners
were predicted and two appeared -- ATR x3.0 (falsified by the capital test) and
EMA150 at $5,000 (untested). Further hourly variants buy noise, not information.

Yahoo caps hourly history at ~730 days. DAILY gold goes back to 2000, roughly
6,500 bars across many distinct cycles: the 2001-2011 bull, the 2011-2015 bear,
the 2015-2018 range, 2019-2020, the 2022 drawdown, 2023-2026. That is a sample
large enough to say something about the ARCHITECTURE rather than generate more
coin flips.

WHAT THIS IS AND IS NOT

This is the same architecture at a different timeframe -- EMA7/15/150 on DAILY
bars, so 7-day, 15-day and 150-day. Holds become weeks, not hours. A pass here
does NOT validate the hourly system; it says the structure has merit and would
justify testing the hourly version properly. A fail says the structure itself
does not work, which the hourly sample was too small to establish.

ACCOUNT SIZE IS NOT A FREE PARAMETER HERE

On daily bars the EMA150 stop sits $100-300 from price. position_oz =
(2% x balance) / stop_dist, floored at the 1 oz minimum lot, so a $1,000 account
funds almost nothing and the test cannot run. $25,000 is the default because it
is roughly the smallest balance at which the daily version is tradeable at all --
which is itself a finding worth stating.

THE SELECTIVITY HYPOTHESIS

Across every hourly cell, the stop reference did not predict the out-of-sample
sign -- trade count did. Under ~500 trades positive, over ~1000 negative, five
for five both ways. That was found by looking across results, so it is a
hypothesis, and it is tested here on data it was not derived from.

Operationalised without look-ahead: require the entry's EMA7/15 separation to
exceed a rolling quantile of its own trailing 250-bar distribution. SELECTIVITY
1.00 takes every signal, 0.50 the strongest half, 0.25 the strongest quarter.
The threshold at each bar uses only prior bars.

BUY-AND-HOLD IS THE BENCHMARK THAT MATTERS

Over 26 years gold went from roughly $280 to $3,600. A strategy that makes money
but loses to buying and holding has not earned its complexity. The report shows
both.

USAGE (Windows 11, beside gold_paper_trader.py)
    python backtest_daily_architecture.py
    python backtest_daily_architecture.py --starting-capital 50000
    python backtest_daily_architecture.py --no-parallel

OUTPUT
    backtest_output\\daily_architecture_report.html
    backtest_output\\daily_architecture_trades.csv
"""

import argparse
import os
import sys
import unittest.mock as mock
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

OUT_DIR = "backtest_output"
OUT_HTML = os.path.join(OUT_DIR, "daily_architecture_report.html")
OUT_CSV = os.path.join(OUT_DIR, "daily_architecture_trades.csv")

WARMUP_BARS = 300            # EMA150 is not a 150-EMA until well past 150 bars
GAP_QUANTILE_WINDOW = 250    # trailing bars for the selectivity threshold
REGIME_LOOKBACK_BARS = 120   # ~6 months on daily bars
REGIME_THRESHOLD_PCT = 8.0   # wider than hourly: daily moves are bigger
OOS_FRACTION = 0.30
BOOTSTRAP_RESAMPLES = 100_000
DEFAULT_CAPITAL = 25_000.0

# ---- variants, fixed before any result is seen -----------------------------
# Stop is held at EMA150 -- the architecture AS DESIGNED. Only the breakeven-hold
# and the selectivity level vary, which are the two open questions.
VARIANTS = [
    ("BE on  · all signals",      True,  1.00),
    ("BE on  · strongest 50%",    True,  0.50),
    ("BE on  · strongest 25%",    True,  0.25),
    ("BE off · all signals",      False, 1.00),
    ("BE off · strongest 50%",    False, 0.50),
    ("BE off · strongest 25%",    False, 0.25),
]

ALPHA = 0.05
N_HYPOTHESES = len(VARIANTS)
ALPHA_CORRECTED = ALPHA / N_HYPOTHESES

RULE_TEXT = [
    "Net P&L over the full period is positive.",
    "Positive net in at least 2 of the 3 regimes (RISING / FALLING / RANGE).",
    f"Bootstrap P(net <= 0) < {ALPHA_CORRECTED*100:.2f}% "
    f"(Bonferroni: {ALPHA*100:.0f}% / {N_HYPOTHESES} variants).",
    "Largest single winner is under 25% of gross wins.",
    f"Positive net out-of-sample (final {OOS_FRACTION*100:.0f}% of the span).",
    "Total return beats buy-and-hold gold over the same period.",
]


def gate_for(selectivity):
    """Entry gate: the EMA7/15 separation must exceed the trailing quantile.
    Top-level + closure-free construction so Windows can pickle the worker."""
    if selectivity >= 1.0:
        def g(row, d):
            return True
    else:
        def g(row, d):
            thr = row.get("GAP_THRESHOLD")
            if thr is None or thr != thr:          # NaN during warmup
                return False
            return abs(float(row["EMA_FAST"]) - float(row["EMA_SLOW"])) >= float(thr)
    return g


def add_inputs(df, selectivity_levels):
    """Rolling quantile of the EMA7/15 gap, computed from PRIOR bars only."""
    gap = (df["EMA_FAST"] - df["EMA_SLOW"]).abs()
    # shift(1) so the current bar never contributes to its own threshold
    for q in sorted({s for s in selectivity_levels if s < 1.0}):
        col = f"GAP_Q_{int(round(q*100))}"
        df[col] = gap.shift(1).rolling(GAP_QUANTILE_WINDOW, min_periods=60).quantile(1.0 - q)
    return df


def classify_regimes(df):
    ret = df["Close"].pct_change(REGIME_LOOKBACK_BARS) * 100.0
    reg = pd.Series("RANGE", index=df.index, dtype=object)
    reg[ret > REGIME_THRESHOLD_PCT] = "RISING"
    reg[ret < -REGIME_THRESHOLD_PCT] = "FALLING"
    reg[ret.isna()] = "UNKNOWN"
    return reg


def run_one(args):
    label, breakeven, selectivity, cache, capital = args

    import importlib
    gpt = importlib.import_module("gold_paper_trader")
    gpt.BREAKEVEN_HOLD_ENABLED = breakeven
    gpt.STARTING_CAPITAL = float(capital)
    gpt.SIZING_EQUITY_CAP = float(capital) * 5.0     # keep sizing proportional to the test size
    gpt.WITHDRAWAL_ENABLED = False                    # 26 years: measure the strategy, not a cap
    gpt.entry_allowed = gate_for(selectivity)

    df = pd.read_pickle(cache)
    if selectivity < 1.0:
        df = df.copy()
        df["GAP_THRESHOLD"] = df[f"GAP_Q_{int(round(selectivity*100))}"]

    sim_start = df.index[WARMUP_BARS]

    state = {
        "account_balance": gpt.STARTING_CAPITAL, "open_positions": [], "setup_direction": 0,
        "last_processed_bar": None, "trade_count": 0, "total_withdrawn": 0.0,
        "initialized": True,
        "pyramid": {"LONG": {"orig_gap": None, "last_add_ts": None, "adds": 0, "fresh_entry_oz": None},
                    "SHORT": {"orig_gap": None, "last_add_ts": None, "adds": 0, "fresh_entry_oz": None}},
    }
    events = []
    real_now = pd.Timestamp.now

    class _SimNow:
        current = None

        @classmethod
        def now(cls, tz=None):
            if cls.current is None:
                return real_now(tz=tz)
            return cls.current.tz_convert(tz) if tz else cls.current

    with mock.patch.object(pd.Timestamp, "now", side_effect=_SimNow.now), \
         mock.patch.object(gpt, "append_trade_log", lambda row: None):
        for ts in df.index[WARMUP_BARS:]:
            _SimNow.current = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
            events.extend(gpt.process_new_bars(df, state))

    return label, events, state, sim_start


def trades_frame(events, regime, sim_start, oos_start):
    ent = {str(e["entry_time"]): e for e in events if e["type"] in ("ENTRY", "ADD")}
    rows = []
    for e in events:
        if e["type"] != "EXIT":
            continue
        ts = pd.Timestamp(e["entry_time"])
        if ts < sim_start:
            continue
        src = ent.get(str(e["entry_time"]), {})
        try:
            reg = regime.asof(ts)
        except Exception:
            reg = "UNKNOWN"
        rows.append({
            "entry_time": e["entry_time"], "exit_time": e.get("exit_time"),
            "direction": e["direction"], "regime": reg if isinstance(reg, str) else "UNKNOWN",
            "sample": "OOS" if ts >= oos_start else "IS",
            "entry_price": src.get("entry_price"), "exit_price": e.get("exit_price"),
            "reason": e.get("reason"), "net_pnl_usd": float(e.get("net_pnl_usd", 0.0)),
        })
    return pd.DataFrame(rows)


def buy_and_hold(df, sim_start, capital):
    sub = df[df.index >= sim_start]
    if sub.empty:
        return 0.0, 0.0
    first, last = float(sub["Close"].iloc[0]), float(sub["Close"].iloc[-1])
    oz = capital / first
    return oz * (last - first), (last / first - 1.0) * 100.0


def bootstrap_p_loss(pnl, seed=42):
    pnl = np.asarray(pnl, dtype=float)
    if len(pnl) < 2:
        return 1.0
    rng = np.random.default_rng(seed)
    tot = rng.choice(pnl, size=(BOOTSTRAP_RESAMPLES, len(pnl)), replace=True).sum(axis=1)
    return float((tot <= 0).mean())


def verdict(tr, bh_net):
    if tr.empty:
        return dict(passed=False, checks=[("no trades", False, "-")], net=0.0, n=0,
                    p_loss=1.0, oos_net=0.0)
    pnl = tr["net_pnl_usd"]
    net = float(pnl.sum())
    regs = {r: float(tr[tr["regime"] == r]["net_pnl_usd"].sum())
            for r in ("RISING", "FALLING", "RANGE") if (tr["regime"] == r).any()}
    n_pos = sum(1 for v in regs.values() if v > 0)
    p_loss = bootstrap_p_loss(pnl)
    wins = pnl[pnl > 0]
    top = float(wins.max() / wins.sum()) if len(wins) and wins.sum() > 0 else 1.0
    oos = tr[tr["sample"] == "OOS"]
    oos_net = float(oos["net_pnl_usd"].sum()) if len(oos) else 0.0

    checks = [
        ("net > 0",                        net > 0,                 f"${net:,.0f}"),
        ("profitable in >= 2 regimes",     n_pos >= 2,              f"{n_pos} of {len(regs)}"),
        (f"P(net<=0) < {ALPHA_CORRECTED*100:.2f}%", p_loss < ALPHA_CORRECTED, f"{p_loss*100:.2f}%"),
        ("top winner < 25% of gross wins", top < 0.25,              f"{top*100:.1f}%"),
        ("out-of-sample net > 0",          oos_net > 0,             f"${oos_net:,.0f} ({len(oos)} trades)"),
        ("beats buy-and-hold",             net > bh_net,            f"${net:,.0f} vs ${bh_net:,.0f}"),
    ]
    return dict(passed=all(c[1] for c in checks), checks=checks, net=net, n=len(tr),
                p_loss=p_loss, oos_net=oos_net, regs=regs)


CSS = """*{box-sizing:border-box}body{margin:0;padding:40px 24px;background:#f6f5f2;
font:15px/1.6 ui-sans-serif,-apple-system,"Segoe UI",system-ui,sans-serif;color:#1c1b19}
.w{max-width:1020px;margin:0 auto}h1{font-size:26px;margin:0 0 6px;letter-spacing:-.02em}
.sub{color:#6b6963;margin:0 0 28px;font-size:14px}
h2{font-size:13px;text-transform:uppercase;letter-spacing:.09em;color:#6b6963;margin:34px 0 13px;font-weight:600}
.card{background:#fff;border:1px solid #e3e0da;border-radius:10px;padding:20px 22px;margin-bottom:16px}
table{width:100%;border-collapse:collapse;font-size:14px}
th{text-align:left;font-size:11px;text-transform:uppercase;letter-spacing:.07em;color:#6b6963;
font-weight:600;padding:0 10px 9px;border-bottom:1px solid #e3e0da}
td{padding:9px 10px;border-bottom:1px solid #f0eee9}tr:last-child td{border-bottom:none}
.n{text-align:right;font-variant-numeric:tabular-nums}
.pos{color:#2f7d5d}.neg{color:#a8432f}
.pass{background:#2f7d5d;color:#fff;padding:2px 9px;border-radius:4px;font-size:11px;font-weight:700}
.fail{background:#a8432f;color:#fff;padding:2px 9px;border-radius:4px;font-size:11px;font-weight:700}
.yes{color:#2f7d5d;font-weight:600}.no{color:#a8432f;font-weight:600}
.rule{background:#eef2f7;border:1px solid #d3dde8;border-left:3px solid #2f6ea8;
border-radius:7px;padding:16px 19px;margin:16px 0}
.rule b{display:block;margin-bottom:7px;font-size:13px}.rule ol{margin:0;padding-left:20px;font-size:13.5px}
.flag{background:#fdf6ec;border:1px solid #e8d9bd;border-left:3px solid #c08a2e;
border-radius:7px;padding:15px 18px;margin:16px 0}.flag b{display:block;margin-bottom:5px;font-size:13px}
.note{font-size:13px;color:#6b6963;margin-top:10px}
code{background:#f0eee9;padding:1px 5px;border-radius:3px;font-size:13px}"""


def money(v):
    return f'<span class="{"pos" if v>0 else ("neg" if v<0 else "")}">{"+" if v>0 else ""}${v:,.0f}</span>'


def build_report(results, verdicts, df, sim_start, oos_start, capital, bh_net, bh_pct):
    rows = ""
    for label, _, _ in VARIANTS:
        if label not in verdicts:
            continue
        v = verdicts[label]
        tr = results[label]["trades"]
        sk = sum(results[label]["skipped"].values())
        badge = '<span class="pass">PASS</span>' if v["passed"] else '<span class="fail">FAIL</span>'
        rows += (f"<tr><td>{label}</td><td class='n'>{v['n']}</td><td class='n'>{sk}</td>"
                 f"<td class='n'>{(tr['net_pnl_usd']>0).mean()*100 if len(tr) else 0:.1f}%</td>"
                 f"<td class='n'>{money(v['net'])}</td><td class='n'>{money(v['oos_net'])}</td>"
                 f"<td class='n'>{v['p_loss']*100:.1f}%</td><td>{badge}</td></tr>")

    detail = ""
    for label, _, _ in VARIANTS:
        if label not in verdicts:
            continue
        v = verdicts[label]
        crows = "".join(f"<tr><td>{n}</td><td class='n'>{val}</td>"
                        f"<td class='{'yes' if ok else 'no'}'>{'meets' if ok else 'fails'}</td></tr>"
                        for n, ok, val in v["checks"])
        detail += (f"<h2>{label}</h2><div class='card'><table>"
                   f"<tr><th>Criterion</th><th class='n'>Measured</th><th>Verdict</th></tr>"
                   f"{crows}</table></div>")

    any_pass = any(v["passed"] for v in verdicts.values())
    if any_pass:
        concl = ("<div class='flag'><b>A variant met the rule</b>"
                 "On ~26 years and many cycles that is materially stronger evidence than "
                 "anything the 2.4-year hourly sample produced. It still is not a decision: "
                 "the next step is a forward paper run on data that did not exist when this "
                 "was written, not deployment.</div>")
    else:
        concl = ("<div class='flag'><b>No variant met the rule</b>"
                 "The EMA7/15/150 architecture does not work on daily bars across ~26 years "
                 "and many cycles. That is the question the hourly sample was too small to "
                 "settle, and it is now settled against the structure rather than against one "
                 "parameterisation. Further variants on this family are not worth running.</div>")

    sel = ""
    for label, _, s in VARIANTS:
        if label in verdicts:
            sel += (f"<tr><td>{label}</td><td class='n'>{s*100:.0f}%</td>"
                    f"<td class='n'>{verdicts[label]['n']}</td>"
                    f"<td class='n'>{money(verdicts[label]['oos_net'])}</td></tr>")

    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>XAUUSD daily architecture test</title><style>{CSS}</style></head><body><div class="w">
<h1>EMA7/15/150 on daily bars &mdash; does the architecture work?</h1>
<p class="sub">{len(df):,} daily bars, {df.index.min():%Y-%m-%d} to {df.index.max():%Y-%m-%d}
&middot; simulated from {sim_start:%Y-%m-%d} &middot; out-of-sample from {oos_start:%Y-%m-%d}
&middot; starting capital ${capital:,.0f}</p>

<div class="rule"><b>Pass rule, fixed before these results were produced</b>
<ol>{''.join(f'<li>{r}</li>' for r in RULE_TEXT)}</ol>
<p class="note" style="margin-bottom:0">All six must hold, applied mechanically by
<code>verdict()</code>. The stop is held at EMA150 &mdash; the architecture as designed.
Only the breakeven-hold and selectivity vary.</p></div>

<h2>Benchmark</h2><div class="card"><table>
<tr><th>Buy and hold gold over the same period</th><th class="n">Return</th><th class="n">On ${capital:,.0f}</th></tr>
<tr><td>{sim_start:%Y-%m-%d} &rarr; {df.index.max():%Y-%m-%d}</td>
<td class="n">{bh_pct:+,.1f}%</td><td class="n">{money(bh_net)}</td></tr></table>
<p class="note">A strategy that makes money but loses to this has not earned its complexity,
its execution risk or its attention. Criterion 6 tests it.</p></div>

<h2>Results</h2><div class="card"><table>
<tr><th>Variant</th><th class="n">Trades</th><th class="n">Rejected</th><th class="n">Win rate</th>
<th class="n">Net</th><th class="n">Out-of-sample</th><th class="n">P(loss)</th><th>Verdict</th></tr>
{rows}</table></div>

{concl}

<h2>The selectivity hypothesis</h2><div class="card"><table>
<tr><th>Variant</th><th class="n">Signals taken</th><th class="n">Trades</th><th class="n">Out-of-sample</th></tr>
{sel}</table>
<p class="note">On the hourly sample, every configuration under ~500 trades was positive
out-of-sample and every one over ~1000 was negative, five for five both ways &mdash; the stop
reference did not predict the sign, the trade count did. That pattern was found by inspecting
results, so it is tested here on data it was not derived from. If selectivity is doing real
work, the strongest-25% rows should beat the all-signals rows out-of-sample.</p></div>

{detail}

<div class="flag"><b>What this still cannot tell you</b>
This is the same architecture at a DIFFERENT timeframe, so a pass does not validate the
hourly system &mdash; it says the structure has merit and would justify testing the hourly
version properly. Daily holds run to weeks, so overnight and weekend gap risk is far larger
than the <code>$1.00/oz</code> round-trip cost models, and that cost is spread over far fewer
trades. GC=F is a continuous futures series, so it carries roll effects that a spot CFD would
not. And the daily version needs roughly ${capital:,.0f} to be tradeable at all, because at
2% risk the EMA150 stop distance will not fund the 1 oz minimum lot on a small account.</div>
</div></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--starting-capital", type=float, default=DEFAULT_CAPITAL)
    ap.add_argument("--no-parallel", action="store_true")
    a = ap.parse_args()

    with open("gold_paper_trader.py", "r", encoding="utf-8", errors="replace") as fh:
        src = fh.read()
    for m in ("real_price", "stop_wrong_side_of_entry", "def stop_level_for", "def entry_allowed"):
        if m not in src:
            sys.exit(f"ABORTED -- gold_paper_trader.py is stale (missing '{m}'). "
                     f"Run: git pull origin main")
    print("gold_paper_trader.py: current.")

    import gold_paper_trader as gpt
    import yfinance as yf

    print("Fetching DAILY gold, full available history...")
    df = None
    for ticker in ["GC=F", "GLD"]:
        d = yf.download(ticker, period="max", interval="1d", progress=False, auto_adjust=False)
        if d is not None and not d.empty:
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = [c[0] for c in d.columns]
            d = d.rename(columns=str.title).dropna()
            # Yahoo's DAILY series is tz-naive while its hourly series is tz-aware,
            # and process_new_bars() calls df.index.tz_convert(). Localize to UTC so
            # the production code path works unchanged. The bar-close filter there
            # (`bar_ts + 1h <= now`) still excludes the current bar, which is the
            # behaviour we want on daily bars too.
            if d.index.tz is None:
                d.index = d.index.tz_localize("UTC")
            print(f"  {ticker}: {len(d):,} bars, {d.index.min():%Y-%m-%d} to {d.index.max():%Y-%m-%d}")
            df = d
            break
    if df is None:
        sys.exit("No daily data available.")

    df = gpt.add_indicators(df.sort_index().copy())
    df = add_inputs(df, [s for _, _, s in VARIANTS])
    if len(df) <= WARMUP_BARS + 200:
        sys.exit(f"Only {len(df)} bars after indicators -- too few for a {WARMUP_BARS}-bar warmup.")

    os.makedirs(OUT_DIR, exist_ok=True)
    cache = os.path.join(OUT_DIR, "_bars_daily.pkl")
    df.to_pickle(cache)

    regime = classify_regimes(df)
    sim_start = df.index[WARMUP_BARS]
    span = df.index.max() - sim_start
    oos_start = sim_start + span * (1 - OOS_FRACTION)
    bh_net, bh_pct = buy_and_hold(df, sim_start, a.starting_capital)

    print(f"  simulating {len(df) - WARMUP_BARS:,} bars from {sim_start:%Y-%m-%d}")
    print(f"  buy-and-hold benchmark: {bh_pct:+,.1f}% (${bh_net:,.0f} on ${a.starting_capital:,.0f})")
    print()
    print("PASS RULE (fixed before results):")
    for i, r in enumerate(RULE_TEXT, 1):
        print(f"  {i}. {r}")
    print()
    print(f"Running {len(VARIANTS)} variants. This takes a few minutes.")

    jobs = [(lab, be, sel, cache, a.starting_capital) for lab, be, sel in VARIANTS]
    if a.no_parallel:
        raw = [run_one(j) for j in jobs]
    else:
        try:
            with ProcessPoolExecutor(max_workers=max(os.cpu_count() or 2, 2)) as pool:
                raw = list(pool.map(run_one, jobs))
        except Exception as exc:
            print(f"  parallel run failed ({exc}); falling back to sequential")
            raw = [run_one(j) for j in jobs]

    results, verdicts = {}, {}
    for label, events, state, s_start in raw:
        tr = trades_frame(events, regime, s_start, oos_start)
        sk = {}
        for e in events:
            if e["type"] == "SIGNAL_SKIPPED":
                sk[e.get("reason", "?")] = sk.get(e.get("reason", "?"), 0) + 1
        results[label] = dict(trades=tr, state=state, skipped=sk)
        verdicts[label] = verdict(tr, bh_net)

    frames = []
    for label, res in results.items():
        f = res["trades"].copy()
        f.insert(0, "variant", label)
        frames.append(f)
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(OUT_CSV, index=False, encoding="utf-8")

    with open(OUT_HTML, "w", encoding="utf-8") as fh:
        fh.write(build_report(results, verdicts, df, sim_start, oos_start,
                              a.starting_capital, bh_net, bh_pct))
    try:
        os.remove(cache)
    except OSError:
        pass

    print()
    print("=" * 76)
    print(f"{'buy and hold':<28} {'':>6}        net ${bh_net:>12,.0f}")
    print("-" * 76)
    for label, _, _ in VARIANTS:
        v = verdicts[label]
        print(f"{'PASS' if v['passed'] else 'FAIL'}  {label:<26} {v['n']:>4} tr  "
              f"net ${v['net']:>12,.0f}  OOS ${v['oos_net']:>11,.0f}")
    print("=" * 76)
    if not any(v["passed"] for v in verdicts.values()):
        print("No variant met the pre-registered rule.")
    print(f"Report: {OUT_HTML}")


if __name__ == "__main__":
    main()
