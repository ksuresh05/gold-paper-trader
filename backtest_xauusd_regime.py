"""
backtest_xauusd_regime.py -- XAUUSD 7/15/150 backtest, split by market regime.

WHY THIS EXISTS
    `python gold_paper_trader.py --backtest` gives one aggregate number. It cannot
    answer the two questions actually open after the 2026-12-22 exit fix:

      1. Does the LONG side work outside a falling market? The live record has
         16 LONG trades, 0 genuine winners -- but gold fell ~18% across that
         window, so a long-biased trend strategy SHOULD have lost there. Unproven
         is not the same as disproven, and only multiple regimes separate them.

      2. Does pyramid #10 survive honest pricing? Its config (1.5x gap / 2 adds /
         6h) was chosen on a sweep that ran the level-priced exit logic, so the
         $68,280 wealth / $3,472 DD figures behind that choice are void.

    This script answers both by segmenting results by regime and direction, and by
    running pyramid ON vs OFF over identical bars.

HOW IT STAYS HONEST
    It does NOT reimplement the strategy. It imports gold_paper_trader and calls
    the real process_new_bars(), using the same pd.Timestamp.now monkey-patch that
    run_backtest() uses. A hand-copied duplicate silently drifts from the deployed
    logic -- which is how the level-priced exit bug survived as long as it did.

    It also REFUSES TO RUN against a gold_paper_trader.py that lacks the
    2026-12-22 fixes. Running this against a stale file produces confident,
    meaningless numbers, which is the exact failure mode this whole exercise
    was about.

USAGE (Windows 11, from the folder holding gold_paper_trader.py)
    python backtest_xauusd_regime.py
    python backtest_xauusd_regime.py --interval-hours 2     (faster, coarser)
    python backtest_xauusd_regime.py --no-parallel          (if the pool misbehaves)

OUTPUT
    backtest_output\\xauusd_regime_report.html   <- styled report, open in a browser
    backtest_output\\xauusd_regime_trades.csv    <- every trade, both configs
    Console prints a short summary only.
"""

import argparse
import os
import sys
import unittest.mock as mock
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

OUT_DIR = "backtest_output"
OUT_HTML = os.path.join(OUT_DIR, "xauusd_regime_report.html")
OUT_CSV = os.path.join(OUT_DIR, "xauusd_regime_trades.csv")

# Regime classification: trailing 30-day return at the moment of entry.
REGIME_LOOKBACK_BARS = 24 * 30
REGIME_THRESHOLD_PCT = 3.0

BOOTSTRAP_RESAMPLES = 100_000


# --------------------------------------------------------------------------
# Stale-file guard
# --------------------------------------------------------------------------

REQUIRED_MARKERS = [
    ("real_price", "real-price exit fix (commit 4794143) -- exits must be priced at "
                   "the bar Close, not the trigger level"),
    ("stop_wrong_side_of_entry", "entry guard (commit f032a3f) -- entries whose stop is "
                                 "already breached must be rejected"),
    ("_git_sync_and_maybe_restart", "VM self-sync (commit 4794143)"),
]


def verify_source_is_current(path="gold_paper_trader.py"):
    """Abort loudly if the strategy file predates the 2026-12-22 fixes."""
    if not os.path.exists(path):
        sys.exit(f"ERROR: {path} not found. Run this from the folder that holds it.")
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        src = fh.read()

    missing = [(m, why) for m, why in REQUIRED_MARKERS if m not in src]
    if missing:
        print("=" * 72)
        print("ABORTED -- gold_paper_trader.py is STALE. Results would be meaningless.")
        print("=" * 72)
        for marker, why in missing:
            print(f"  missing '{marker}'")
            print(f"    -> {why}")
        print()
        print("Update it first:")
        print("    git pull origin main")
        print("or download the current gold_paper_trader.py from")
        print("    https://github.com/ksuresh05/gold-paper-trader")
        sys.exit(1)

    # The old level-priced exit must be gone, not merely supplemented.
    for bad in ("exit_price = stop_price", "exit_price = breakeven_stop",
                "triggered_price = stop_price"):
        if bad in src:
            sys.exit(f"ABORTED -- '{bad}' still present in {path}. The level-priced "
                     f"exit was not fully removed; every profit figure would be inflated.")

    print("gold_paper_trader.py: current (real-price exits + entry guard present).")


# --------------------------------------------------------------------------
# Simulation -- drives the REAL process_new_bars()
# --------------------------------------------------------------------------

def _fresh_state(gpt):
    return {
        "account_balance": gpt.STARTING_CAPITAL,
        "open_positions": [],
        "setup_direction": 0,
        "last_processed_bar": None,
        "trade_count": 0,
        "total_withdrawn": 0.0,
        "initialized": True,
        "pyramid": {
            "LONG": {"orig_gap": None, "last_add_ts": None, "adds": 0, "fresh_entry_oz": None},
            "SHORT": {"orig_gap": None, "last_add_ts": None, "adds": 0, "fresh_entry_oz": None},
        },
    }


def run_one_config(args):
    """Worker. Returns (label, events, final_state). Top-level so Windows can pickle it."""
    label, pyramid_enabled, interval_hours, cache_path = args

    import importlib
    gpt = importlib.import_module("gold_paper_trader")
    gpt.PYRAMID_ENABLED = pyramid_enabled

    df = pd.read_pickle(cache_path)

    sim_start = df.index.min() + pd.Timedelta(days=gpt.ROLLING_WINDOW_DAYS)
    sim_end = df.index.max()

    state = _fresh_state(gpt)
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
        while t <= sim_end:
            _SimNow.current = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
            events.extend(gpt.process_new_bars(df, state))
            t += pd.Timedelta(hours=interval_hours)

    return label, events, state, sim_start


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------

def classify_regimes(df):
    """RISING / FALLING / RANGE per bar, from the trailing 30-day return."""
    ret = df["Close"].pct_change(REGIME_LOOKBACK_BARS) * 100.0
    regime = pd.Series("RANGE", index=df.index, dtype=object)
    regime[ret > REGIME_THRESHOLD_PCT] = "RISING"
    regime[ret < -REGIME_THRESHOLD_PCT] = "FALLING"
    regime[ret.isna()] = "UNKNOWN"
    return regime


def trades_frame(events, regime, sim_start=None):
    """One row per closed trade, tagged with the regime prevailing at entry.

    Trades entered before sim_start come from the first simulated check replaying
    the trailing 60-day window -- they are an artifact of bootstrapping, not
    signals the live system would have generated, and the regime lookback is not
    yet defined that early. They are excluded.
    """
    # Pyramid tranches are emitted as type "ADD", not "ENTRY" -- indexing only
    # ENTRY left add-trades with no entry_price and reported "Adds: 0" while the
    # trade count plainly showed adds had happened.
    entries = {str(e["entry_time"]): e for e in events if e["type"] in ("ENTRY", "ADD")}
    rows = []
    for e in events:
        if e["type"] != "EXIT":
            continue
        ent = entries.get(str(e["entry_time"]), {})
        ts = pd.Timestamp(e["entry_time"])
        if sim_start is not None and ts < sim_start:
            continue
        try:
            reg = regime.asof(ts)
        except Exception:
            reg = "UNKNOWN"
        rows.append({
            "entry_time": e["entry_time"],
            "exit_time": e.get("exit_time"),
            "direction": e["direction"],
            "regime": reg if isinstance(reg, str) else "UNKNOWN",
            "is_add": bool(ent.get("is_add", False)),
            "entry_price": ent.get("entry_price"),
            "exit_price": e.get("exit_price"),
            "reason": e.get("reason"),
            "net_pnl_usd": e.get("net_pnl_usd", 0.0),
        })
    return pd.DataFrame(rows)


def summarize(group):
    n = len(group)
    if n == 0:
        return dict(n=0, wins=0, win_rate=0.0, net=0.0, avg_win=0.0, avg_loss=0.0, wl=float("nan"))
    p = group["net_pnl_usd"].astype(float)
    w, l = p[p > 0], p[p <= 0]
    return dict(
        n=n, wins=len(w), win_rate=len(w) / n * 100.0, net=p.sum(),
        avg_win=w.mean() if len(w) else 0.0,
        avg_loss=l.mean() if len(l) else 0.0,
        wl=(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() != 0 else float("nan"),
    )


def bootstrap(pnl, resamples=BOOTSTRAP_RESAMPLES, seed=42):
    pnl = np.asarray(pnl, dtype=float)
    if len(pnl) < 2:
        return None
    rng = np.random.default_rng(seed)
    totals = rng.choice(pnl, size=(resamples, len(pnl)), replace=True).sum(axis=1)
    return dict(
        p5=float(np.percentile(totals, 5)),
        median=float(np.percentile(totals, 50)),
        p95=float(np.percentile(totals, 95)),
        p_loss=float((totals <= 0).mean() * 100.0),
    )


def outlier_dependence(pnl):
    p = sorted((float(x) for x in pnl), reverse=True)
    total = sum(p)
    return dict(
        total=total,
        ex_top1=total - sum(p[:1]),
        ex_top2=total - sum(p[:2]),
        ex_top5=total - sum(p[:5]),
        top1_share=(p[0] / sum(x for x in p if x > 0) * 100.0) if p and sum(x for x in p if x > 0) else 0.0,
    )


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

CSS = """
*{box-sizing:border-box}body{margin:0;padding:40px 24px;background:#f6f5f2;
font:15px/1.6 ui-sans-serif,-apple-system,"Segoe UI",system-ui,sans-serif;color:#1c1b19}
.w{max-width:1000px;margin:0 auto}h1{font-size:26px;margin:0 0 6px;letter-spacing:-.02em}
.sub{color:#6b6963;margin:0 0 30px;font-size:14px}
h2{font-size:13px;text-transform:uppercase;letter-spacing:.09em;color:#6b6963;
margin:36px 0 14px;font-weight:600}
.card{background:#fff;border:1px solid #e3e0da;border-radius:10px;padding:20px 22px;margin-bottom:16px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:1px;
background:#e3e0da;border:1px solid #e3e0da;border-radius:10px;overflow:hidden;margin-bottom:8px}
.kpi{background:#fff;padding:17px 19px}
.kpi .l{font-size:11px;text-transform:uppercase;letter-spacing:.07em;color:#6b6963;margin-bottom:6px}
.kpi .v{font-size:24px;font-weight:600;letter-spacing:-.02em}
.kpi .d{font-size:12px;color:#8a877f;margin-top:4px}
table{width:100%;border-collapse:collapse;font-size:14px}
th{text-align:left;font-size:11px;text-transform:uppercase;letter-spacing:.07em;
color:#6b6963;font-weight:600;padding:0 10px 9px;border-bottom:1px solid #e3e0da}
td{padding:9px 10px;border-bottom:1px solid #f0eee9}tr:last-child td{border-bottom:none}
.n{text-align:right;font-variant-numeric:tabular-nums}
.pos{color:#2f7d5d}.neg{color:#a8432f}
.long{color:#a8432f;font-weight:600;font-size:12px}.short{color:#2f6ea8;font-weight:600;font-size:12px}
.flag{background:#fdf6ec;border:1px solid #e8d9bd;border-left:3px solid #c08a2e;
border-radius:7px;padding:15px 18px;margin:16px 0}
.flag b{display:block;margin-bottom:5px;font-size:13px}
.ok{background:#f0f6f2;border-color:#cfe3d7;border-left-color:#2f7d5d}
.note{font-size:13px;color:#6b6963;margin-top:10px}
code{background:#f0eee9;padding:1px 5px;border-radius:3px;font-size:13px}
"""


def money(v):
    cls = "pos" if v > 0 else ("neg" if v < 0 else "")
    return f'<span class="{cls}">{"+" if v > 0 else ""}${v:,.2f}</span>'


def seg_table(df, by):
    head = f"<tr><th>{by.title()}</th><th class='n'>Trades</th><th class='n'>Win rate</th>" \
           "<th class='n'>Avg win</th><th class='n'>Avg loss</th><th class='n'>W:L</th>" \
           "<th class='n'>Net</th></tr>"
    body = ""
    for key in sorted(df[by].dropna().unique()):
        s = summarize(df[df[by] == key])
        if s["n"] == 0:
            continue
        label = key
        if by == "direction":
            label = f'<span class="{key.lower()}">{key}</span>'
        wl = "-" if s["wl"] != s["wl"] else f"{s['wl']:.1f}:1"
        body += (f"<tr><td>{label}</td><td class='n'>{s['n']}</td>"
                 f"<td class='n'>{s['win_rate']:.1f}%</td>"
                 f"<td class='n'>${s['avg_win']:,.2f}</td>"
                 f"<td class='n'>${s['avg_loss']:,.2f}</td>"
                 f"<td class='n'>{wl}</td><td class='n'>{money(s['net'])}</td></tr>")
    return f"<table>{head}{body}</table>"


def build_report(results, df, regime, interval_hours):
    primary_label = "pyramid ON (as deployed)"
    main = results[primary_label]["trades"]
    main_state = results[primary_label]["state"]

    overall = summarize(main)
    bs = bootstrap(main["net_pnl_usd"]) if len(main) > 1 else None
    od = outlier_dependence(main["net_pnl_usd"]) if len(main) else None

    long_df = main[main["direction"] == "LONG"]
    long_sum = summarize(long_df)
    long_by_regime = ""
    if len(long_df):
        long_by_regime = seg_table(long_df, "regime")

    # pyramid comparison
    cmp_rows = ""
    for label, res in results.items():
        s = summarize(res["trades"])
        st = res["state"]
        wealth = st["account_balance"] + st["total_withdrawn"]
        adds = int(res["trades"]["is_add"].sum()) if len(res["trades"]) else 0
        cmp_rows += (f"<tr><td>{label}</td><td class='n'>{s['n']}</td>"
                     f"<td class='n'>{adds}</td><td class='n'>{s['win_rate']:.1f}%</td>"
                     f"<td class='n'>{money(s['net'])}</td>"
                     f"<td class='n'>${wealth:,.2f}</td></tr>")

    skipped_note = ""
    sk = results[primary_label]["skipped"]
    if sk:
        parts = ", ".join(f"{k}: {v}" for k, v in sorted(sk.items()))
        skipped_note = f"<p class='note'>Entries rejected before sizing &mdash; {parts}</p>"

    # long-side verdict
    rising = long_df[long_df["regime"] == "RISING"] if len(long_df) else long_df
    if len(rising) == 0:
        verdict = ("<div class='flag'><b>The long side is still unanswered</b>"
                   "No LONG trades occurred in a RISING regime over this window, so this "
                   "backtest cannot settle whether the long side works. It remains "
                   "<i>unproven</i>, not disproven.</div>")
    else:
        rs = summarize(rising)
        cls = "flag ok" if rs["net"] > 0 else "flag"
        verb = "does produce" if rs["net"] > 0 else "still does not produce"
        verdict = (f"<div class='{cls}'><b>The long side in a rising market</b>"
                   f"{rs['n']} LONG trades in a RISING regime, {rs['wins']} winners "
                   f"({rs['win_rate']:.1f}%), net {money(rs['net'])}. The long side {verb} "
                   f"profit once the regime is not falling.</div>")

    bs_html = ""
    if bs:
        bs_html = f"""<h2>Is the result distinguishable from luck?</h2><div class="card">
        <table><tr><th>Bootstrap, {BOOTSTRAP_RESAMPLES:,} resamples</th><th class="n">Total net</th></tr>
        <tr><td>5th percentile</td><td class="n">{money(bs['p5'])}</td></tr>
        <tr><td>Median</td><td class="n">{money(bs['median'])}</td></tr>
        <tr><td>95th percentile</td><td class="n">{money(bs['p95'])}</td></tr>
        <tr><td>P(total &le; 0)</td><td class="n">{bs['p_loss']:.1f}%</td></tr></table>
        <p class="note">Resampling assumes the observed trades are representative, and treats
        them as independent draws from one pool. It cannot tell you whether the next regime
        resembles this sample &mdash; only the regime split above speaks to that.</p></div>"""

    od_html = ""
    if od:
        od_html = f"""<h2>Outlier dependence</h2><div class="card"><table>
        <tr><th>Trades excluded</th><th class="n">Net</th></tr>
        <tr><td>none</td><td class="n">{money(od['total'])}</td></tr>
        <tr><td>largest winner</td><td class="n">{money(od['ex_top1'])}</td></tr>
        <tr><td>top 2</td><td class="n">{money(od['ex_top2'])}</td></tr>
        <tr><td>top 5</td><td class="n">{money(od['ex_top5'])}</td></tr></table>
        <p class="note">Largest winner is {od['top1_share']:.0f}% of gross wins. If the net
        collapses after removing two or three trades, the edge rests on those trades, not on
        the rule set.</p></div>"""

    span = f"{df.index.min():%Y-%m-%d} to {df.index.max():%Y-%m-%d}"
    reg_counts = regime.value_counts()
    reg_mix = ", ".join(f"{k} {v / len(regime) * 100:.0f}%" for k, v in reg_counts.items()
                        if k != "UNKNOWN")

    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>XAUUSD backtest by regime</title><style>{CSS}</style></head><body><div class="w">
<h1>XAUUSD 7/15/150 &mdash; backtest by regime</h1>
<p class="sub">{len(df):,} hourly bars, {span} &middot; simulated every {interval_hours}h
&middot; real-price exits + entry guard &middot; regime mix: {reg_mix}</p>

<div class="kpis">
<div class="kpi"><div class="l">Trades</div><div class="v">{overall['n']}</div>
<div class="d">vs 35 in the live record</div></div>
<div class="kpi"><div class="l">Win rate</div><div class="v">{overall['win_rate']:.1f}%</div>
<div class="d">{overall['wins']} winners</div></div>
<div class="kpi"><div class="l">Net P&amp;L</div><div class="v">{money(overall['net'])}</div>
<div class="d">from ${main_state and 1000:,.0f} start</div></div>
<div class="kpi"><div class="l">Total wealth</div>
<div class="v">${main_state['account_balance'] + main_state['total_withdrawn']:,.0f}</div>
<div class="d">balance + withdrawn</div></div>
</div>
{skipped_note}

{verdict}

<h2>By direction</h2><div class="card">{seg_table(main, 'direction')}</div>

<h2>By regime</h2><div class="card">{seg_table(main, 'regime')}
<p class="note">Regime is the trailing 30-day return at entry: RISING above
+{REGIME_THRESHOLD_PCT:.0f}%, FALLING below &minus;{REGIME_THRESHOLD_PCT:.0f}%, RANGE between.
This is the column the live record could not provide &mdash; it covered one falling regime only.</p></div>

{f'<h2>Long side, by regime</h2><div class="card">{long_by_regime}</div>' if long_by_regime else ''}

<h2>Pyramid #10, revalidated</h2><div class="card"><table>
<tr><th>Config</th><th class="n">Trades</th><th class="n">Adds</th><th class="n">Win rate</th>
<th class="n">Net</th><th class="n">Wealth</th></tr>{cmp_rows}</table>
<p class="note">Identical bars and identical entry signals; the only difference is whether
pyramid tranches are opened. The original choice of 1.5x / 2 adds / 6h was made on a sweep
that used level-priced exits, so this is the first honest read on whether it adds anything.</p></div>

{bs_html}
{od_html}

<div class="flag"><b>What this still does not tell you</b>
Yahoo caps hourly history at ~730 days, so this covers about two years &mdash; a period in
which gold was unusually strong and then fell hard. It is more than one regime, but it is not
many cycles. Costs are modelled as <code>$1.00/oz</code> round trip, which covers spread but
not slippage on stop fills or weekend gaps. Paper fills are assumed at the bar Close.</div>
</div></body></html>"""


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval-hours", type=int, default=1,
                    help="simulated check cadence; 2 or 3 runs faster and coarser")
    ap.add_argument("--no-parallel", action="store_true",
                    help="run configs sequentially")
    a = ap.parse_args()

    verify_source_is_current()

    import gold_paper_trader as gpt

    print(f"Fetching {gpt.MASTER_FETCH_PERIOD} of {gpt.INTERVAL} data...")
    df = gpt.fetch_master_data().sort_index()
    df = gpt.add_indicators(df.copy())
    print(f"  {len(df):,} bars, {df.index.min():%Y-%m-%d} to {df.index.max():%Y-%m-%d}")

    os.makedirs(OUT_DIR, exist_ok=True)
    cache = os.path.join(OUT_DIR, "_bars.pkl")
    df.to_pickle(cache)

    regime = classify_regimes(df)

    configs = [
        ("pyramid ON (as deployed)", True, a.interval_hours, cache),
        ("pyramid OFF", False, a.interval_hours, cache),
    ]

    n_checks = int((df.index.max() - (df.index.min() + pd.Timedelta(days=gpt.ROLLING_WINDOW_DAYS))
                    ).total_seconds() / 3600 / a.interval_hours)
    print(f"Simulating {n_checks:,} checks x {len(configs)} configs. This takes a few minutes.")

    raw = []
    if a.no_parallel:
        for c in configs:
            raw.append(run_one_config(c))
    else:
        try:
            with ProcessPoolExecutor(max_workers=len(configs)) as pool:
                raw = list(pool.map(run_one_config, configs))
        except Exception as exc:
            print(f"  parallel run failed ({exc}); falling back to sequential")
            raw = [run_one_config(c) for c in configs]

    results = {}
    for label, events, state, sim_start in raw:
        t = trades_frame(events, regime, sim_start)
        skipped = {}
        for e in events:
            if e["type"] == "SIGNAL_SKIPPED":
                skipped[e.get("reason", "?")] = skipped.get(e.get("reason", "?"), 0) + 1
        results[label] = dict(trades=t, state=state, skipped=skipped)

    frames = []
    for label, res in results.items():
        f = res["trades"].copy()
        f.insert(0, "config", label)
        frames.append(f)
    pd.concat(frames, ignore_index=True).to_csv(OUT_CSV, index=False, encoding="utf-8")

    html = build_report(results, df, regime, a.interval_hours)
    with open(OUT_HTML, "w", encoding="utf-8") as fh:
        fh.write(html)

    try:
        os.remove(cache)
    except OSError:
        pass

    # Brief console summary only.
    print()
    print("=" * 60)
    main_t = results["pyramid ON (as deployed)"]["trades"]
    s = summarize(main_t)
    print(f"Trades {s['n']}  |  win rate {s['win_rate']:.1f}%  |  net ${s['net']:,.2f}")
    longs = summarize(main_t[main_t["direction"] == "LONG"])
    shorts = summarize(main_t[main_t["direction"] == "SHORT"])
    print(f"  LONG  {longs['n']:>4} trades, {longs['wins']:>3} wins, net ${longs['net']:>10,.2f}")
    print(f"  SHORT {shorts['n']:>4} trades, {shorts['wins']:>3} wins, net ${shorts['net']:>10,.2f}")
    for reg in ("RISING", "FALLING", "RANGE"):
        sub = main_t[main_t["regime"] == reg]
        if len(sub):
            rs = summarize(sub)
            print(f"  {reg:<8} {rs['n']:>4} trades, net ${rs['net']:>10,.2f}")
    print("=" * 60)
    print(f"Report: {OUT_HTML}")
    print(f"Trades: {OUT_CSV}")


if __name__ == "__main__":
    main()
