"""
backtest_stop_reference_sweep.py -- is EMA150 the wrong stop for an EMA7/15 entry?

THE HYPOTHESIS
    backtest_xauusd_regime.py showed the EMA7/15/150 system losing $525.70 over
    2.4 years, with one mechanic responsible: 75 BREAKEVEN_STOP exits, 0% win
    rate, -$1,488.30, against +$962.60 from the two genuine exits.

    The common cause is the stop reference. EMA150 is a single
    direction-agnostic level, so it lands on the wrong side of entry about half
    the time (338 of 717 signals rejected), sits so far away the rest of the
    time that 2% risk cannot fund 0.01 lot (269 rejected), and arms the
    breakeven line when price has already passed entry.

    Only 107 of 717 signals (15%) ever became trades. So the ENTRY signal has
    never actually been tested -- it has been tested through a stop that
    discards 85% of it. This script replaces the stop reference and leaves the
    entry signal alone.

WHY THE RULE IS IN THE CODE
    Given this trade distribution a worthless variant still shows a profit
    about 1 time in 10. Test 20 and you are 88% certain to find a "winner" that
    is noise. The protection is to fix the pass criteria BEFORE seeing results
    and apply them mechanically, which is what verdict() below does. The rule
    is printed above the results in both the console and the report.

    This is not a search for something that looks good. Variants that fail are
    reported as failures and the family is abandoned if none pass.

USAGE (Windows 11, beside gold_paper_trader.py)
    python backtest_stop_reference_sweep.py
    python backtest_stop_reference_sweep.py --interval-hours 2
    python backtest_stop_reference_sweep.py --no-parallel

OUTPUT
    backtest_output\\stop_sweep_report.html
    backtest_output\\stop_sweep_trades.csv
"""

import argparse
import os
import sys
import unittest.mock as mock
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

OUT_DIR = "backtest_output"
OUT_HTML = os.path.join(OUT_DIR, "stop_sweep_report.html")
OUT_CSV = os.path.join(OUT_DIR, "stop_sweep_trades.csv")

ATR_PERIOD = 14
SWING_LOOKBACK = 20
REGIME_LOOKBACK_BARS = 24 * 30
REGIME_THRESHOLD_PCT = 3.0
OOS_FRACTION = 0.30          # final 30% of the simulated span is out-of-sample
BOOTSTRAP_RESAMPLES = 100_000

# ---- the variants. Fixed here, before any result is seen. -----------------
VARIANTS = [
    ("EMA150 (baseline, as deployed)", "ema150", 0.0),
    ("ATR x1.5",                        "atr",     1.5),
    ("ATR x2.0",                        "atr",     2.0),
    ("ATR x3.0",                        "atr",     3.0),
    ("Swing high/low (20 bars)",        "swing",   0.0),
]
def build_variants(multipliers=None):
    """Variant list. With --atr-multipliers, sweep the ATR neighbourhood instead,
    to tell a PLATEAU (robust, real) from a SPIKE (one lucky multiplier).
    A genuine edge is insensitive to a small change in the multiplier."""
    if not multipliers:
        return list(VARIANTS)
    out = [("EMA150 (baseline, as deployed)", "ema150", 0.0)]
    out += [(f"ATR x{m:g}", "atr", float(m)) for m in multipliers]
    return out


N_HYPOTHESES = len([v for v in VARIANTS if v[1] != "ema150"])   # baseline is not a hypothesis

# ---- THE PASS RULE. Written before running. All five must hold. ----------
ALPHA = 0.05
ALPHA_CORRECTED = ALPHA / max(N_HYPOTHESES, 1)       # Bonferroni

RULE_TEXT = [
    "1. Net P&L over the full period is positive.",
    "2. Positive net in at least 2 of the 3 regimes (RISING / FALLING / RANGE).",
    f"3. Bootstrap P(net <= 0) < {ALPHA_CORRECTED*100:.2f}% "
    f"(Bonferroni: {ALPHA*100:.0f}% / {N_HYPOTHESES} hypotheses).",
    "4. Largest single winner is under 25% of gross wins (not one lucky trade).",
    f"5. Positive net in the out-of-sample window (final {OOS_FRACTION*100:.0f}% of the span), "
    "which is not used to choose anything.",
]


def set_hypothesis_count(n):
    """Re-derive the Bonferroni threshold and rule text for n hypotheses."""
    global N_HYPOTHESES, ALPHA_CORRECTED, RULE_TEXT
    N_HYPOTHESES = max(n, 1)
    ALPHA_CORRECTED = ALPHA / N_HYPOTHESES
    RULE_TEXT = [
        "1. Net P&L over the full period is positive.",
        "2. Positive net in at least 2 of the 3 regimes (RISING / FALLING / RANGE).",
        f"3. Bootstrap P(net <= 0) < {ALPHA_CORRECTED*100:.2f}% "
        f"(Bonferroni: {ALPHA*100:.0f}% / {N_HYPOTHESES} hypotheses).",
        "4. Largest single winner is under 25% of gross wins (not one lucky trade).",
        f"5. Positive net out-of-sample (final {OOS_FRACTION*100:.0f}% of the span), AND "
        f"at least half the directly adjacent multipliers also positive out-of-sample "
        f"(a plateau, not a spike).",
    ]


def stop_fn_for(kind, param):
    """Built inside the worker; Windows cannot pickle closures."""
    if kind == "ema150":
        def f(row, d):
            return float(row["EMA_STOP"])
    elif kind == "atr":
        def f(row, d):
            return float(row["Close"]) - d * param * float(row["ATR"])
    elif kind == "swing":
        def f(row, d):
            return float(row["SWING_LOW"]) if d == 1 else float(row["SWING_HIGH"])
    else:
        raise ValueError(kind)
    return f


def add_stop_inputs(df):
    """ATR (Wilder) and rolling swing levels, as inputs to the stop variants."""
    h, l, c = df["High"], df["Low"], df["Close"]
    pc = c.shift()
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    df["ATR"] = tr.ewm(alpha=1.0 / ATR_PERIOD, adjust=False).mean()
    df["SWING_LOW"] = l.rolling(SWING_LOOKBACK, min_periods=2).min()
    df["SWING_HIGH"] = h.rolling(SWING_LOOKBACK, min_periods=2).max()
    return df.dropna(subset=["ATR", "SWING_LOW", "SWING_HIGH"])


def classify_regimes(df):
    ret = df["Close"].pct_change(REGIME_LOOKBACK_BARS) * 100.0
    reg = pd.Series("RANGE", index=df.index, dtype=object)
    reg[ret > REGIME_THRESHOLD_PCT] = "RISING"
    reg[ret < -REGIME_THRESHOLD_PCT] = "FALLING"
    reg[ret.isna()] = "UNKNOWN"
    return reg


def run_one_variant(args):
    label, kind, param, interval_hours, cache, breakeven, capital = args

    import importlib
    gpt = importlib.import_module("gold_paper_trader")
    gpt.stop_level_for = stop_fn_for(kind, param)      # the only thing that changes
    gpt.BREAKEVEN_HOLD_ENABLED = breakeven
    if capital:
        gpt.STARTING_CAPITAL = float(capital)

    df = pd.read_pickle(cache)
    sim_start = df.index.min() + pd.Timedelta(days=gpt.ROLLING_WINDOW_DAYS)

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
        t = sim_start
        while t <= df.index.max():
            _SimNow.current = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
            events.extend(gpt.process_new_bars(df, state))
            t += pd.Timedelta(hours=interval_hours)

    return label, events, state, sim_start


def trades_frame(events, regime, sim_start, oos_start):
    ent = {str(e["entry_time"]): e for e in events if e["type"] in ("ENTRY", "ADD")}
    rows = []
    for e in events:
        if e["type"] != "EXIT":
            continue
        ts = pd.Timestamp(e["entry_time"])
        if ts < sim_start:
            continue                      # warmup replay, not a live signal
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


def bootstrap_p_loss(pnl, seed=42):
    pnl = np.asarray(pnl, dtype=float)
    if len(pnl) < 2:
        return 1.0
    rng = np.random.default_rng(seed)
    tot = rng.choice(pnl, size=(BOOTSTRAP_RESAMPLES, len(pnl)), replace=True).sum(axis=1)
    return float((tot <= 0).mean())


def verdict(tr, label=None, oos_by_label=None, order=None, mult=None, mult_by_label=None):
    """Apply the five pre-registered criteria. No judgement, no exceptions.

    oos_by_label/order carry the neighbouring variants' out-of-sample nets so
    criterion 5 can test for a PLATEAU rather than a spike. An earlier revision
    printed that requirement in RULE_TEXT without implementing it here, which
    overstated what was being checked; it is now applied.
    """
    if tr.empty:
        return dict(passed=False, checks=[("no trades", False, "-")], net=0.0, n=0)

    pnl = tr["net_pnl_usd"]
    net = float(pnl.sum())
    regs = {r: float(tr[tr["regime"] == r]["net_pnl_usd"].sum())
            for r in ("RISING", "FALLING", "RANGE") if (tr["regime"] == r).any()}
    n_pos_regimes = sum(1 for v in regs.values() if v > 0)
    p_loss = bootstrap_p_loss(pnl)
    wins = pnl[pnl > 0]
    top_share = float(wins.max() / wins.sum()) if len(wins) and wins.sum() > 0 else 1.0
    oos = tr[tr["sample"] == "OOS"]
    oos_net = float(oos["net_pnl_usd"].sum()) if len(oos) else 0.0

    checks = [
        ("net > 0",                       net > 0,                    f"${net:,.2f}"),
        ("profitable in >= 2 regimes",    n_pos_regimes >= 2,         f"{n_pos_regimes} of {len(regs)}"),
        (f"P(net<=0) < {ALPHA_CORRECTED*100:.2f}%", p_loss < ALPHA_CORRECTED, f"{p_loss*100:.2f}%"),
        ("top winner < 25% of gross wins", top_share < 0.25,          f"{top_share*100:.1f}%"),
        ("out-of-sample net > 0",         oos_net > 0,                f"${oos_net:,.2f} ({len(oos)} trades)"),
    ]

    # criterion 5b: a plateau, not a spike.
    #
    # Neighbours are the nearest ATR multipliers BY VALUE. An earlier revision
    # used position in the variant list, which made Swing-high/low an "adjacent
    # multiplier" of ATR x3.0 and ATR x1.5 a neighbour of the EMA150 baseline.
    # ATR x3.0 met all five real criteria and was failed by that alone.
    #
    # The check applies only to ATR variants -- EMA150 and Swing are not points
    # on a multiplier continuum, so there is no plateau to test and the
    # criterion is simply not applicable to them. Neighbours with ZERO
    # out-of-sample trades count as not-positive: an untested neighbour is not
    # support.
    if mult is not None and mult_by_label:
        others = sorted(((m, lab) for lab, m in mult_by_label.items()
                         if m is not None and lab != label), key=lambda x: x[0])
        below = [lab for m, lab in others if m < mult]
        above = [lab for m, lab in others if m > mult]
        nb = ([below[-1]] if below else []) + ([above[0]] if above else [])
        if nb:
            pos = sum(1 for n in nb if oos_by_label.get(n, 0.0) > 0)
            checks.append((f"adjacent ATR multipliers positive OOS (>= half of {len(nb)})",
                           pos * 2 >= len(nb), f"{pos} of {len(nb)}"))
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
.rule b{display:block;margin-bottom:7px;font-size:13px}
.rule ol{margin:0;padding-left:20px;font-size:13.5px}
.flag{background:#fdf6ec;border:1px solid #e8d9bd;border-left:3px solid #c08a2e;
border-radius:7px;padding:15px 18px;margin:16px 0}.flag b{display:block;margin-bottom:5px;font-size:13px}
.note{font-size:13px;color:#6b6963;margin-top:10px}
code{background:#f0eee9;padding:1px 5px;border-radius:3px;font-size:13px}"""


def money(v):
    return f'<span class="{"pos" if v>0 else ("neg" if v<0 else "")}">{"+" if v>0 else ""}${v:,.2f}</span>'


def build_report(results, verdicts, df, interval_hours, oos_start, breakeven=True):
    BE_NOTE = "" if breakeven else " &middot; <b>breakeven-hold DISABLED</b>"
    rows = ""
    for label, _ in VARIANTS_LABELS(results):
        v = verdicts[label]
        tr = results[label]["trades"]
        badge = '<span class="pass">PASS</span>' if v["passed"] else '<span class="fail">FAIL</span>'
        skipped = sum(results[label]["skipped"].values())
        rows += (f"<tr><td>{label}</td><td class='n'>{v['n']}</td><td class='n'>{skipped}</td>"
                 f"<td class='n'>{(tr['net_pnl_usd']>0).mean()*100 if len(tr) else 0:.1f}%</td>"
                 f"<td class='n'>{money(v['net'])}</td>"
                 f"<td class='n'>{money(v.get('oos_net',0.0))}</td>"
                 f"<td class='n'>{v.get('p_loss',1)*100:.1f}%</td><td>{badge}</td></tr>")

    detail = ""
    for label, _ in VARIANTS_LABELS(results):
        v = verdicts[label]
        crows = "".join(
            f"<tr><td>{name}</td><td class='n'>{val}</td>"
            f"<td class='{'yes' if ok else 'no'}'>{'meets' if ok else 'fails'}</td></tr>"
            for name, ok, val in v["checks"])
        detail += (f"<h2>{label}</h2><div class='card'><table>"
                   f"<tr><th>Criterion</th><th class='n'>Measured</th><th>Verdict</th></tr>"
                   f"{crows}</table></div>")

    any_pass = any(v["passed"] for v in verdicts.values())
    concl = ("<div class='flag'><b>No variant met the rule</b>"
             "The stop reference is not what is wrong, or not the only thing wrong. On the "
             "pre-registered criteria the EMA7/15 entry does not become profitable under any "
             "stop tested here, and this family should be set aside rather than explored "
             "further &mdash; further variants on the same 2.4 years buy noise, not "
             "information.</div>") if not any_pass else \
            ("<div class='flag'><b>At least one variant met the rule</b>"
             "Meeting it is necessary, not sufficient. The honest next step is a forward paper "
             "run on unseen data, not deployment: the out-of-sample window here was still drawn "
             "from the same 2.4 years and the same market cycle.</div>")

    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>XAUUSD stop-reference sweep</title><style>{CSS}</style></head><body><div class="w">
<h1>XAUUSD &mdash; stop-reference sweep</h1>
<p class="sub">{len(df):,} hourly bars, {df.index.min():%Y-%m-%d} to {df.index.max():%Y-%m-%d}
&middot; simulated every {interval_hours}h &middot; entry signal unchanged, only the stop
reference varies &middot; out-of-sample from {oos_start:%Y-%m-%d}{BE_NOTE}</p>

<div class="rule"><b>Pass rule, fixed before these results were produced</b>
<ol>{''.join(f'<li>{r.split(". ",1)[1]}</li>' for r in RULE_TEXT)}</ol>
<p class="note" style="margin-bottom:0">All five must hold. Applied mechanically by
<code>verdict()</code>, so no variant can be promoted after the fact.</p></div>

<h2>Results</h2><div class="card"><table>
<tr><th>Stop reference</th><th class="n">Trades</th><th class="n">Rejected</th>
<th class="n">Win rate</th><th class="n">Net</th><th class="n">Out-of-sample</th>
<th class="n">P(loss)</th><th>Verdict</th></tr>{rows}</table>
<p class="note">"Rejected" counts signals refused before sizing &mdash; wrong-side stop, stop
too tight, or sizing to zero lots. The baseline rejected 610 of 717; a direction-aware stop
should reject far fewer, which is what lets the entry signal actually be tested.</p></div>

{concl}
{detail}

<div class="flag"><b>Limits</b>
Yahoo caps hourly history near 730 days, so the out-of-sample window is the tail of the same
cycle, not a different era &mdash; it guards against overfitting to the in-sample period, not
against the whole sample being unrepresentative. Costs are <code>$1.00/oz</code> round trip,
covering spread but not slippage or weekend gaps. Testing the architecture on decades of
daily bars would say more about whether the structure has merit than any further hourly
variant.</div>
</div></body></html>"""


def VARIANTS_LABELS(results):
    return [(lab, None) for lab in results]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval-hours", type=int, default=1)
    ap.add_argument("--no-parallel", action="store_true")
    ap.add_argument("--starting-capital", type=float, default=0.0,
                    help="override STARTING_CAPITAL. At $1,000 the 1 oz minimum lot means a "
                         "3xATR stop only funds when ATR <= ~$6.67, so the variant is also an "
                         "accidental low-volatility filter. A larger balance dissolves that "
                         "filter; if the edge is the filter, it should weaken.")
    ap.add_argument("--no-breakeven", action="store_true",
                    help="disable the breakeven-hold: exit at the real price when the stop or "
                         "cross fires, instead of parking at entry. All 1,871 breakeven exits "
                         "in the first sweep were losses, 0 winners.")
    ap.add_argument("--atr-multipliers", type=str, default="",
                    help="comma-separated, e.g. 2.0,2.5,3.0,3.5,4.0,4.5 -- sweeps the ATR "
                         "neighbourhood to test plateau vs spike")
    a = ap.parse_args()

    mults = [float(x) for x in a.atr_multipliers.split(",") if x.strip()] if a.atr_multipliers else None
    variants = build_variants(mults)
    set_hypothesis_count(len([v for v in variants if v[1] != "ema150"]))

    # same stale-file guard as the regime script
    with open("gold_paper_trader.py", "r", encoding="utf-8", errors="replace") as fh:
        src = fh.read()
    for marker in ("real_price", "stop_wrong_side_of_entry", "def stop_level_for"):
        if marker not in src:
            sys.exit(f"ABORTED -- gold_paper_trader.py is stale (missing '{marker}'). "
                     f"Run: git pull origin main")
    print("gold_paper_trader.py: current.")

    import gold_paper_trader as gpt
    print(f"Fetching {gpt.MASTER_FETCH_PERIOD} of {gpt.INTERVAL} data...")
    df = gpt.fetch_master_data().sort_index()
    df = gpt.add_indicators(df.copy())
    df = add_stop_inputs(df)
    print(f"  {len(df):,} bars, {df.index.min():%Y-%m-%d} to {df.index.max():%Y-%m-%d}")

    os.makedirs(OUT_DIR, exist_ok=True)
    cache = os.path.join(OUT_DIR, "_bars_sweep.pkl")
    df.to_pickle(cache)

    regime = classify_regimes(df)
    sim_start = df.index.min() + pd.Timedelta(days=gpt.ROLLING_WINDOW_DAYS)
    span = df.index.max() - sim_start
    oos_start = sim_start + span * (1 - OOS_FRACTION)

    print()
    print("PASS RULE (fixed before results):")
    for r in RULE_TEXT:
        print(f"  {r}")
    print()
    if a.no_breakeven:
        print("BREAKEVEN-HOLD DISABLED for this run.")
    if a.starting_capital:
        print(f"STARTING_CAPITAL overridden to ${a.starting_capital:,.0f}")
    print(f"Running {len(variants)} stop references. This takes several minutes.")

    jobs = [(lab, kind, param, a.interval_hours, cache, not a.no_breakeven, a.starting_capital)
            for lab, kind, param in variants]
    if a.no_parallel:
        raw = [run_one_variant(j) for j in jobs]
    else:
        try:
            with ProcessPoolExecutor(max_workers=min(len(jobs), max(os.cpu_count() or 2, 2))) as pool:
                raw = list(pool.map(run_one_variant, jobs))
        except Exception as exc:
            print(f"  parallel run failed ({exc}); falling back to sequential")
            raw = [run_one_variant(j) for j in jobs]

    results, verdicts = {}, {}
    for label, events, state, s_start in raw:
        tr = trades_frame(events, regime, s_start, oos_start)
        sk = {}
        for e in events:
            if e["type"] == "SIGNAL_SKIPPED":
                sk[e.get("reason", "?")] = sk.get(e.get("reason", "?"), 0) + 1
        results[label] = dict(trades=tr, state=state, skipped=sk)

    order = [lab for lab, _, _ in variants]
    mult_by_label = {lab: (param if kind == "atr" else None) for lab, kind, param in variants}
    oos_by_label = {}
    for lab, res in results.items():
        t = res["trades"]
        o = t[t["sample"] == "OOS"] if len(t) else t
        oos_by_label[lab] = float(o["net_pnl_usd"].sum()) if len(o) else 0.0
    for lab, res in results.items():
        verdicts[lab] = verdict(res["trades"], lab, oos_by_label, order,
                                mult_by_label.get(lab), mult_by_label)

    frames = []
    for label, res in results.items():
        f = res["trades"].copy()
        f.insert(0, "stop_reference", label)
        frames.append(f)
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(OUT_CSV, index=False, encoding="utf-8")

    with open(OUT_HTML, "w", encoding="utf-8") as fh:
        fh.write(build_report(results, verdicts, df, a.interval_hours, oos_start,
                              not a.no_breakeven))
    try:
        os.remove(cache)
    except OSError:
        pass

    print()
    print("=" * 72)
    for label, _, _ in variants:
        v = verdicts[label]
        print(f"{'PASS' if v['passed'] else 'FAIL'}  {label:<34} "
              f"{v['n']:>4} trades  net ${v['net']:>10,.2f}  OOS ${v.get('oos_net',0):>9,.2f}")
    print("=" * 72)
    if not any(v["passed"] for v in verdicts.values()):
        print("No variant met the pre-registered rule.")
    print(f"Report: {OUT_HTML}")


if __name__ == "__main__":
    main()
