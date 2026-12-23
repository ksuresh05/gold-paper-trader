"""
Gold (XAUUSD) 9/20/EMA100 Paper Trading Tracker
---------------------------------------------------------------------
PURPOSE: Runs the SAME validated signal logic from gold_v1_long_history_1h.py
(9/20 EMA cross + pullback entry, trend filter vs EMA20, fixed stop at
EMA100 at entry, exit on stop hit or opposite 9/20 cross) against live
1-hour gold data, on a schedule (run via Windows Task Scheduler, same
pattern as your Upstox auto-start).

This is a TRACKER, not an order-placer: it tells you what to do (enter
LONG/SHORT, or exit an open position) and you place/close the trade
yourself on your Pepperstone cTrader demo account. It maintains its own
persistent state file (state/paper_state.json) so each hourly run picks
up where the last one left off -- open position, account balance, full
trade history.

RULES (identical to the validated backtest):
  Entry: 9 EMA crosses 20 EMA -> setup ON -> price pulls back and touches
         the 9 EMA -> trend filter (Close vs EMA20) -> enter at Close
  Stop:  fixed at the EMA100 value captured at entry time, never trails
  Exit:  stop hit, OR 9 EMA crosses back the other way vs 20 EMA
         (whichever the most recent completed 1h bar shows)
  Sizing: 2% risk per trade, based on account balance CAPPED AT $5,000
          for sizing purposes (position size stops growing past that
          equity level, but trading continues past $5,000 real balance)
  Leverage: 1:200, capped at 20% of theoretical margin as a safety buffer
  No withdrawal logic -- pure compounding (up to the $5,000 sizing cap)

SETUP (Windows Task Scheduler, matching your UpstoxTradingBot pattern):
  1. This script should run once per hour, a few minutes after each new
     1h gold candle closes (e.g. at :05 past the hour) so the latest
     completed bar is available from the data feed.
  2. Use run_paper_trader.bat to launch it (see that file for the exact
     command). Point Task Scheduler at the .bat file, trigger hourly.
  3. Each run appends to state/paper_state.json and state/trade_log.csv.
     Check html/paper_trading_report.html after each run, or open it
     any time to see current status and full trade history.

Run manually to test:
    pip install yfinance pandas numpy
    python3 gold_paper_trader.py
"""

import sys
import subprocess
import pandas as pd
import numpy as np
import yfinance as yf
import json
import os
from datetime import datetime, timezone

# ----------------------------- CONFIG ---------------------------------
TICKER = "GC=F"
FALLBACK_TICKERS = ["MGC=F", "GLD"]
INTERVAL = "1h"
PERIOD = "60d"   # only need recent bars for live signal generation, not the full history
EMA_FAST = 7
EMA_SLOW = 15
EMA_STOP = 150
ATR_PERIOD = 14   # kept for reference/diagnostics even though USE_ATR_TRAIL=False

# ------------------------- SESSION FILTER (UNTESTED vs the backtest) ------------------------
# The validated backtest ran on ALL hours, no session restriction. This filter is a new,
# not-yet-validated rule being tested during paper trading: only take NEW entries during
# London+NY overlap hours, on the theory that thinner Asian-session liquidity produces more
# false crosses / noise-driven stop-outs (consistent with the tight-stop fragility flagged
# repeatedly by the backtest's sanity checks). Set SESSION_FILTER_ENABLED=False to revert to
# the exact validated 24/5 behavior for comparison.
SESSION_FILTER_ENABLED = False
SESSION_START_HOUR_GMT = 8    # London open, approx
SESSION_END_HOUR_GMT = 21     # NY afternoon, approx -- covers London+NY overlap and NY session

GIT_COMMIT_EACH_CHECK = True  # main_continuous() commits+pushes state/html after every check

# Pull from origin before each cycle and re-exec if the code changed, so a push
# to GitHub reaches the VM without anyone logging in. Mirrors step 0 of
# run_paper_trading.sh in the sensex_nifty_options repo.
GIT_SELF_SYNC = True
                                # when True, so a GitHub repo can serve as a viewable-without-SSH
                                # source of truth for a host running the continuous loop directly
                                # (e.g. a systemd service on a VM). Set False to disable (e.g. if
                                # running somewhere without git/network access to push, or if you
                                # only want to check state via direct SSH/file access).

STATE_DIR = "state"
STATE_FILE = os.path.join(STATE_DIR, "paper_state.json")
TRADE_LOG_CSV = os.path.join(STATE_DIR, "trade_log.csv")
HTML_DIR = "html"
OUTPUT_HTML = os.path.join(HTML_DIR, "paper_trading_report.html")

# ------------------------- ACCOUNT / RISK CONFIG ------------------------
STARTING_CAPITAL = 1000.0
RISK_PCT = 2.0
SIZING_EQUITY_CAP = 5000.0   # position sizing uses min(actual_balance, this cap) --
                              # so growth compounds normally below $5,000, and position
                              # size stops increasing further above it, but trading
                              # and compounding continue past $5,000 real balance.

# ------------------------- PROFIT WITHDRAWAL CONFIG (matches the backtest's cap mode) ------------------------
WITHDRAWAL_ENABLED = True
WITHDRAWAL_CAP_LEVEL = 5000.0   # once balance would exceed this on a winning trade, everything
                                  # above it is withdrawn immediately -- the trading account itself
                                  # never compounds past this level again, though trading continues
                                  # at that fixed size. Matches gold_v1_long_history_1h.py's
                                  # WITHDRAWAL_MODE="cap" behavior exactly, so paper results are
                                  # comparable to the validated 7/15/150 backtest.

# ------------------------- PEPPERSTONE MARGIN / LOT CONFIG ------------------------
PEPPERSTONE_LOT_SIZE_OZ = 100.0
PEPPERSTONE_MIN_LOT = 0.01
PEPPERSTONE_LEVERAGE = 200
MARGIN_SAFETY_FRACTION = 0.20
ROUND_TRIP_COST_PER_OZ = 1.00
MIN_STOP_DIST_USD = 0.50

# ------------------------- PYRAMID ADD CONFIG ------------------------
# From the validated parameter sweep: configuration #10 (conservative).
# When a fresh entry's direction already has one or more open positions AND
# the EMA7/15 gap has widened to >= PYRAMID_GAP_MULTIPLE x the gap at the
# original fresh entry, open an additional tranche (sized with the SAME 2%
# risk formula on the CURRENT EMA150 stop distance), subject to:
#   - at most PYRAMID_MAX_ADDS adds per original fresh entry
#   - at least PYRAMID_COOLDOWN_HOURS between adds (and between original
#     entry and the first add)
#   - trend confirmation (close still on correct side of EMA_SLOW)
# Each add becomes an INDEPENDENT tranche in state["open_positions"] with
# its own entry price, its own EMA150 stop, its own breakeven-hold. The
# existing exit logic (process_new_bars) handles every tranche identically.
#
# GRANDFATHERING: positions already open when this feature is first
# activated are NOT touched by pyramid logic (their direction's pyramid
# metadata stays uninitialized until they close and a brand-new fresh
# entry fires). This keeps the first upgrade run safe.
# Breakeven-hold: when a stop/cross trigger fires at a loss, do NOT exit -- park the
# position with a stop at entry. This was the strategy's stated edge ("converts losers
# to scratches"). Honest pricing shows it does not work: across 2,784 backtested trades
# on 5 stop references, all 1,871 breakeven exits were losses, 0 winners, because the
# line is armed AFTER price has already passed entry. Set False to exit at the real
# price instead of parking. See claude/xauusd-backtest-verdict-2026-12-22.md.
BREAKEVEN_HOLD_ENABLED = True

PYRAMID_ENABLED = True
PYRAMID_GAP_MULTIPLE = 1.5
PYRAMID_MAX_ADDS = 2
PYRAMID_COOLDOWN_HOURS = 6


def _try_fetch(ticker, retries=2, backoff_sec=3):
    import time
    for attempt in range(retries):
        try:
            df = yf.download(ticker, period=PERIOD, interval=INTERVAL, progress=False)
            if not df.empty:
                return df
        except Exception as e:
            print(f"  {ticker} attempt {attempt+1} raised: {e}")
        if attempt < retries - 1:
            time.sleep(backoff_sec)
    return pd.DataFrame()


def fetch_data():
    tickers_to_try = [TICKER] + FALLBACK_TICKERS
    for ticker in tickers_to_try:
        print(f"Trying {ticker} ({INTERVAL} interval, {PERIOD} period)...")
        df = _try_fetch(ticker)
        if not df.empty:
            if ticker != TICKER:
                print(f"NOTE: {TICKER} was unavailable -- using fallback ticker {ticker} instead.")
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [c[0] for c in df.columns]
            df = df.rename(columns=str.title)
            df = df.dropna()
            return df
    raise RuntimeError(
        f"No data returned for {TICKER} or any fallback ({FALLBACK_TICKERS}). "
        f"Try again shortly, or check your network connection."
    )


def add_indicators(df):
    df["EMA_FAST"] = df["Close"].ewm(span=EMA_FAST, adjust=False).mean()
    df["EMA_SLOW"] = df["Close"].ewm(span=EMA_SLOW, adjust=False).mean()
    df["EMA_STOP"] = df["Close"].ewm(span=EMA_STOP, adjust=False).mean()

    diff = df["EMA_FAST"] - df["EMA_SLOW"]
    prev_diff = diff.shift()
    df["CROSS"] = 0
    df.loc[(prev_diff <= 0) & (diff > 0), "CROSS"] = 1
    df.loc[(prev_diff >= 0) & (diff < 0), "CROSS"] = -1

    return df.dropna(subset=["EMA_FAST", "EMA_SLOW", "EMA_STOP"])


def _in_session_window(ts):
    """
    Checks whether a bar's timestamp falls within the allowed session window
    (SESSION_START_HOUR_GMT to SESSION_END_HOUR_GMT), converting to GMT/UTC
    first regardless of the timestamp's original timezone. Only gates NEW
    entries -- an already-open position is managed/exited regardless of
    session, since abandoning risk management because the clock struck 9pm
    would be worse than the session filter itself.
    """
    ts_gmt = ts.tz_convert("UTC") if ts.tzinfo is not None else ts.tz_localize("UTC")
    hour = ts_gmt.hour
    return SESSION_START_HOUR_GMT <= hour < SESSION_END_HOUR_GMT


# ------------------------- STATE MANAGEMENT ------------------------

def load_state():
    """
    State schema:
    {
      "account_balance": float,
      "open_positions": [
          {"direction": "LONG"/"SHORT", "entry_time": iso str, "entry_price": float,
           "stop_price": float, "stop_dist_usd": float, "position_oz": float,
           "position_lots": float,
           "breakeven_stop_price": float (optional, only present once armed)},
          ... (zero or more -- MULTIPLE simultaneous positions allowed, no cap,
               no same-direction restriction)
      ],
      "setup_direction": 0/1/-1,   # tracks "cross happened, waiting for pullback touch"
                                    # across runs, same as the backtest's setup_direction
      "last_processed_bar": iso str or null,  # the last 1h bar timestamp already acted on,
                                                 # prevents reprocessing the same bar twice
      "trade_count": int
    }
    """
    if not os.path.exists(STATE_FILE):
        return {
            "account_balance": STARTING_CAPITAL,
            "open_positions": [],
            "setup_direction": 0,
            "last_processed_bar": None,  # None is a sentinel meaning "never initialized" --
                                          # main()/run_once() fills this in on the very first
                                          # run using the latest available bar at that moment,
                                          # so a fresh start never replays historical signals.
            "trade_count": 0,
            "total_withdrawn": 0.0,
            "initialized": False  # flips to True once the fresh-start bootstrap has run once
        }
    with open(STATE_FILE, "r") as f:
        state = json.load(f)
    state.setdefault("total_withdrawn", 0.0)  # migration for state files saved before this field existed
    # Migration: older state files (single-position era) have "open_position"
    # (dict or null) instead of "open_positions" (list). Convert on load so
    # an existing state file doesn't silently break or lose an already-open
    # position when this version is deployed.
    if "open_position" in state and "open_positions" not in state:
        old_pos = state.pop("open_position")
        state["open_positions"] = [old_pos] if old_pos is not None else []
    state.setdefault("open_positions", [])
    # Migration for pyramid-add feature. If no pyramid metadata exists,
    # initialize it as "uninitialized" for both directions -- any positions
    # already open at this point are GRANDFATHERED (they stay managed by
    # the baseline logic only; pyramid adds never attach to them). New
    # pyramid cycles start only when all positions in a direction close
    # and a brand-new fresh entry fires in that direction.
    state.setdefault("pyramid", {
        "LONG":  {"orig_gap": None, "last_add_ts": None, "adds": 0, "fresh_entry_oz": None},
        "SHORT": {"orig_gap": None, "last_add_ts": None, "adds": 0, "fresh_entry_oz": None},
    })
    for d in ("LONG", "SHORT"):
        state["pyramid"].setdefault(d, {"orig_gap": None, "last_add_ts": None, "adds": 0, "fresh_entry_oz": None})
    return state


def save_state(state):
    os.makedirs(STATE_DIR, exist_ok=True)
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, default=str)


def append_trade_log(row_dict):
    """
    Upserts by entry_time (unique per trade, since only one position is
    open at a time). An ENTRY writes a new OPEN row; the matching EXIT
    later updates that SAME row to CLOSED with exit details, rather than
    appending a second row for the same trade.
    """
    os.makedirs(STATE_DIR, exist_ok=True)
    log_df = read_trade_log()

    if not log_df.empty and (log_df["entry_time"].astype(str) == str(row_dict["entry_time"])).any():
        idx = log_df.index[log_df["entry_time"].astype(str) == str(row_dict["entry_time"])][0]
        # Build the updated row as a fresh Series with object dtype and
        # reassign the whole row at once -- avoids per-cell dtype coercion
        # errors when a column that was previously empty/blank (inferred
        # as float64 by pandas) needs to hold a string value like a
        # timestamp on close.
        for col in log_df.columns:
            if col not in row_dict:
                row_dict[col] = log_df.loc[idx, col]
        log_df = log_df.astype(object)
        log_df.loc[idx] = pd.Series(row_dict)
    else:
        log_df = pd.concat([log_df.astype(object) if not log_df.empty else log_df,
                             pd.DataFrame([row_dict])], ignore_index=True)

    log_df.to_csv(TRADE_LOG_CSV, mode="w", header=True, index=False)


def read_trade_log():
    if os.path.exists(TRADE_LOG_CSV):
        return pd.read_csv(TRADE_LOG_CSV)
    return pd.DataFrame(columns=[
        "entry_time", "exit_time", "direction", "status", "entry_price", "exit_price",
        "stop_price", "position_oz", "position_lots", "gross_pnl_usd", "cost_usd",
        "net_pnl_usd", "account_balance", "withdrawal_usd", "total_withdrawn"
    ])


# ------------------------- SIZING ------------------------

def max_position_oz(gold_price, sizing_equity):
    margin_per_oz = gold_price / PEPPERSTONE_LEVERAGE
    theoretical_max_oz = sizing_equity / margin_per_oz
    return theoretical_max_oz * MARGIN_SAFETY_FRACTION


def round_to_lot_step(oz):
    lots = oz / PEPPERSTONE_LOT_SIZE_OZ
    lots_rounded = (lots // PEPPERSTONE_MIN_LOT) * PEPPERSTONE_MIN_LOT
    return lots_rounded * PEPPERSTONE_LOT_SIZE_OZ


def entry_allowed(row, d):
    """Gate on a NEW entry, after the cross/pullback/trend conditions pass.
    d is +1 for LONG, -1 for SHORT. Default True -- no additional filter.

    Extracted as the one extension point for entry filters, so selectivity
    hypotheses can be tested by substituting this rather than duplicating
    process_new_bars(). SESSION_FILTER_ENABLED remains a separate, older
    special case and is unaffected.
    """
    return True


def stop_level_for(row, d):
    """Initial stop level for a NEW position. d is +1 for LONG, -1 for SHORT.

    Isolated into one function purely so alternative stop references (ATR,
    swing) can be backtested by substituting this, instead of duplicating
    process_new_bars() -- a hand-copied strategy is how the level-priced exit
    bug survived for months. Default behaviour is unchanged: the EMA150 level,
    the same single direction-agnostic value used since this script was written.
    """
    return float(row["EMA_STOP"])


def compute_position_size(account_balance, stop_dist_usd, gold_price):
    sizing_equity = min(account_balance, SIZING_EQUITY_CAP)
    risk_dollars = sizing_equity * (RISK_PCT / 100)
    position_oz = risk_dollars / stop_dist_usd
    margin_cap_oz = max_position_oz(gold_price, sizing_equity)
    position_oz = min(position_oz, margin_cap_oz)
    position_oz = round_to_lot_step(position_oz)
    return position_oz


# ------------------------- SIGNAL PROCESSING ------------------------

def _reset_pyramid_if_direction_flat(state):
    """When all positions in a direction have closed, clear that direction's
    pyramid metadata so the next fresh entry starts a new pyramid cycle."""
    for direction in ("LONG", "SHORT"):
        if not any(p["direction"] == direction for p in state["open_positions"]):
            state["pyramid"][direction] = {"orig_gap": None, "last_add_ts": None,
                                             "adds": 0, "fresh_entry_oz": None}


def _try_pyramid_adds(row, ts, state, events):
    """For each direction with an ACTIVE pyramid cycle (orig_gap set at the
    original fresh entry), check whether this bar meets the add criteria and
    open a new tranche if so.

    Add criteria (configuration #10 from the validated sweep):
      - at least PYRAMID_COOLDOWN_HOURS since original entry or last add
      - fewer than PYRAMID_MAX_ADDS adds already in this cycle
      - current |EMA_FAST - EMA_SLOW| >= PYRAMID_GAP_MULTIPLE * orig_gap
      - trend confirmation (close still on correct side of EMA_SLOW)
      - standard stop-distance / sizing viability checks
    A tranche carries is_add=True in its position dict and in the trade log
    so it's distinguishable from a fresh entry in the report / audit trail.
    """
    if not PYRAMID_ENABLED:
        return
    for direction in ("LONG", "SHORT"):
        d = 1 if direction == "LONG" else -1
        same_dir_open = [p for p in state["open_positions"] if p["direction"] == direction]
        if not same_dir_open:
            continue
        meta = state["pyramid"][direction]
        if meta["orig_gap"] is None or meta["orig_gap"] <= 0:
            # grandfathered: no pyramid cycle active for this direction
            continue
        if meta["adds"] >= PYRAMID_MAX_ADDS:
            continue
        # cooldown check (timestamp-based so it survives service restarts)
        if meta["last_add_ts"] is not None:
            hours_since = (pd.Timestamp(ts) - pd.Timestamp(meta["last_add_ts"])).total_seconds() / 3600.0
            if hours_since < PYRAMID_COOLDOWN_HOURS:
                continue
        # gap-widening trigger
        current_gap = abs(row["EMA_FAST"] - row["EMA_SLOW"])
        if current_gap < meta["orig_gap"] * PYRAMID_GAP_MULTIPLE:
            continue
        # trend confirmation
        if d == 1 and row["Close"] <= row["EMA_SLOW"]:
            continue
        if d == -1 and row["Close"] >= row["EMA_SLOW"]:
            continue
        # sizing viability
        entry_price = row["Close"]
        initial_stop = stop_level_for(row, d)
        # The stop must sit on the PROTECTIVE side of entry. The trend filter above
        # only tests EMA_SLOW, so EMA150 can be above price on a LONG (below on a
        # SHORT) -- the "stop" is then already breached at entry, which is not a
        # coherent trade. abs() on the next line would hide it entirely.
        # See claude/xauusd-verdict-2026-12-22.md.
        if (d == 1 and initial_stop >= entry_price) or (d == -1 and initial_stop <= entry_price):
            events.append({"type": "SIGNAL_SKIPPED", "reason": "stop_wrong_side_of_entry",
                           "entry_time": str(ts), "direction": direction,
                           "entry_price": round(entry_price, 2),
                           "stop_price": round(initial_stop, 2)})
            continue
        stop_dist = abs(entry_price - initial_stop)
        if stop_dist < MIN_STOP_DIST_USD:
            continue
        position_oz = compute_position_size(state["account_balance"], stop_dist, entry_price)
        if position_oz <= 0:
            continue
        # open the tranche (independent position; existing exit logic handles it)
        new_position = {
            "direction": direction,
            "entry_time": str(ts),
            "entry_price": entry_price,
            "stop_price": initial_stop, "stop_dist_usd": stop_dist,
            "position_oz": position_oz,
            "position_lots": position_oz / PEPPERSTONE_LOT_SIZE_OZ,
            "is_add": True,
        }
        state["open_positions"].append(new_position)
        meta["adds"] += 1
        meta["last_add_ts"] = str(ts)
        trade_record = {
            "entry_time": str(ts), "exit_time": "",
            "direction": direction, "status": "OPEN",
            "entry_price": round(entry_price, 2), "exit_price": "",
            "stop_price": round(initial_stop, 2),
            "position_oz": round(position_oz, 2),
            "position_lots": round(position_oz / PEPPERSTONE_LOT_SIZE_OZ, 2),
            "gross_pnl_usd": "", "cost_usd": "", "net_pnl_usd": "",
            "account_balance": round(state["account_balance"], 2),
            "withdrawal_usd": 0.0, "total_withdrawn": round(state["total_withdrawn"], 2),
            "is_add": True, "add_number": meta["adds"],
            "gap_ratio_vs_entry": round(current_gap / meta["orig_gap"], 2),
        }
        append_trade_log(trade_record)
        events.append({"type": "ADD", **trade_record})


def process_new_bars(df, state):
    """
    Walks forward through any 1h bars not yet processed (per state's
    last_processed_bar), applying entry/exit logic to EVERY open position,
    one bar at a time. Only ever acts on fully CLOSED bars -- the most
    recent row from yfinance may be a still-forming current-hour bar,
    which is excluded to avoid acting on incomplete data.

    ENTRY LOGIC: UNCHANGED from the original live script -- same
    EMA_FAST/EMA_SLOW cross + pullback-touch + trend-filter conditions,
    same EMA150-based stop_price computed at entry, same
    compute_position_size() risk-based sizing. NOT the inverted-stop-fixed
    version -- this deliberately keeps the original entry/sizing logic
    exactly as currently deployed.

    EXIT LOGIC: MODIFIED. Both exit triggers (EMA150 stop hit, OR
    opposite-cross) now go through a profit check before actually closing
    the trade:
      - If the position is CURRENTLY PROFITABLE when a trigger fires,
        exit immediately (same as before).
      - If NOT profitable, do NOT exit -- instead, arm a BREAKEVEN STOP at
        the position's own entry price and keep the position open. The
        trade only closes once price returns to that breakeven level (or
        a LATER trigger re-evaluates as profitable).
      - Since the EMA150 stop is specifically designed to fire when the
        trade IS losing, this means it will almost always convert into a
        breakeven-hold rather than an immediate exit -- a deliberate,
        confirmed design choice, not an oversight.

    MULTIPLE SIMULTANEOUS POSITIONS: state["open_positions"] is a LIST.
    A new valid signal opens an ADDITIONAL position alongside any already
    open -- no limit on count, no restriction to same-direction-only.
    Each position is sized independently via the UNCHANGED
    compute_position_size() (risk-based on EMA150 stop distance), so
    total exposure grows with each additional open trade.

    Returns a list of "events" (dicts) describing what happened on each
    processed bar. Mutates state in place.
    """
    events = []

    now_utc = pd.Timestamp.now(tz="UTC")
    df_closed = df[df.index.tz_convert("UTC") + pd.Timedelta(hours=1) <= now_utc]

    if state["last_processed_bar"] is not None:
        last_ts = pd.Timestamp(state["last_processed_bar"])
        df_closed = df_closed[df_closed.index > last_ts]

    if df_closed.empty:
        return events

    for ts, row in df_closed.iterrows():
        # --- MANAGE ALL OPEN POSITIONS (each checked independently) ---
        still_open = []
        for pos in state["open_positions"]:
            d = 1 if pos["direction"] == "LONG" else -1

            # BREAKEVEN STOP CHECK (only active once armed): if a prior
            # trigger found THIS position unprofitable, a stop was set at
            # ITS entry price. Checked first, using the same conservative
            # same-bar logic (adverse wick checked before anything else
            # this bar).
            # ---------------------------------------------------------------
            # REAL-PRICE EXIT RULE (ported from mcx_goldpetal_trader.py)
            #
            # Every exit decision AND every exit fill uses the bar's actual
            # Close -- never the trigger LEVEL (EMA150 stop or breakeven line).
            #
            # This is the same defect that was found and fixed on MCX Gold
            # Petal, where pricing exits at the EMA150 level "produced
            # fictional profits in 96% of STOP exits" and the honest win rate
            # fell from 64.7% to 37.3%. XAUUSD never received that fix.
            #
            # How it went wrong here: the entry trend filter only tests
            # EMA_SLOW (EMA15), so a LONG can open while EMA150 sits ABOVE
            # price. Then Low <= stop_price is true on the very next bar, and
            # because the old code used the LEVEL as both the profitability
            # test and the fill, stop > entry made it "profitable" by
            # construction and it exited at a price that never traded. Such
            # trades can only ever win. Live log 2026-12-22: 12 of 35 trades,
            # all winners, exit == stop to the cent, $227 of $708 gross wins.
            #
            # SCOPE OF THAT RULE -- it applies to levels the market never
            # traded. It does NOT apply to the breakeven stop, which rests at
            # this position's own ENTRY price: a price the market demonstrably
            # traded, by construction. Filling there is realistic, and a
            # resting stop does not wait for the Close.
            #
            # An earlier revision applied the Close rule to the breakeven leg
            # as well AND inverted its direction (`real_price >= breakeven_stop`
            # for a LONG), which fires when the trade is back in PROFIT. That
            # turned the breakeven-hold from a scratch mechanism into a
            # take-the-first-profitable-close mechanism: on synthetic bars all
            # 75 breakeven exits filled in the trade's favour, median +$1.20,
            # 46 of them booked as wins. Reverted to the correct direction.
            # ---------------------------------------------------------------
            real_price = float(row["Close"])        # what the market actually is

            breakeven_stop = pos.get("breakeven_stop_price")
            # Fires when price comes BACK to entry, which is what a stop does.
            hit_breakeven = breakeven_stop is not None and (
                (d == 1 and float(row["Low"]) <= breakeven_stop) or
                (d == -1 and float(row["High"]) >= breakeven_stop)
            )

            exit_price = None
            exit_reason = None

            if hit_breakeven:
                # Fill at the resting level, but no better than the bar's open,
                # so a bar that gaps straight through entry is not credited with
                # a fill it could not have had.
                _open = float(row["Open"])
                exit_price = min(breakeven_stop, _open) if d == 1 else max(breakeven_stop, _open)
                exit_reason = "BREAKEVEN_STOP"
            else:
                # EMA150 stop hit, or opposite-cross. Re-evaluated every bar
                # for every still-open position independently.
                stop_price = pos["stop_price"]
                hit_stop = (d == 1 and row["Low"] <= stop_price) or \
                           (d == -1 and row["High"] >= stop_price)
                opposite_cross = row["CROSS"] == (-d)

                if hit_stop or opposite_cross:
                    # Judge profitability on the REAL price, not the level.
                    is_profitable = (real_price - pos["entry_price"]) * d > 0
                    if is_profitable or not BREAKEVEN_HOLD_ENABLED:
                        exit_price = real_price     # fill at the market
                        exit_reason = "STOP" if hit_stop else "OPPOSITE_CROSS"
                    else:
                        # NOT profitable at the real price -- do NOT exit.
                        # Arm/re-arm the breakeven stop at this position's entry.
                        pos["breakeven_stop_price"] = pos["entry_price"]

            if exit_price is not None:
                result = "WIN" if (exit_price - pos["entry_price"]) * d > 0 else "LOSS"

                position_oz = pos["position_oz"]
                gross_pnl = (exit_price - pos["entry_price"]) * position_oz
                if pos["direction"] == "SHORT":
                    gross_pnl = (pos["entry_price"] - exit_price) * position_oz
                cost = ROUND_TRIP_COST_PER_OZ * position_oz
                net_pnl = gross_pnl - cost

                state["account_balance"] += net_pnl
                state["trade_count"] += 1

                withdrawal_this_trade = 0.0
                if WITHDRAWAL_ENABLED and state["account_balance"] > WITHDRAWAL_CAP_LEVEL:
                    withdrawal_this_trade = state["account_balance"] - WITHDRAWAL_CAP_LEVEL
                    state["account_balance"] = WITHDRAWAL_CAP_LEVEL
                    state["total_withdrawn"] += withdrawal_this_trade

                trade_record = {
                    "entry_time": pos["entry_time"], "exit_time": str(ts),
                    "direction": pos["direction"], "status": "CLOSED",
                    "entry_price": round(pos["entry_price"], 2),
                    "exit_price": round(exit_price, 2),
                    "stop_price": round(pos["stop_price"], 2),
                    "position_oz": round(position_oz, 2),
                    "position_lots": round(pos["position_lots"], 2),
                    "gross_pnl_usd": round(gross_pnl, 2),
                    "cost_usd": round(cost, 2),
                    "net_pnl_usd": round(net_pnl, 2),
                    "account_balance": round(state["account_balance"], 2),
                    "withdrawal_usd": round(withdrawal_this_trade, 2),
                    "total_withdrawn": round(state["total_withdrawn"], 2)
                }
                append_trade_log(trade_record)
                events.append({"type": "EXIT", "reason": exit_reason,
                                "result": result, **trade_record})
                # This position closed -- do NOT add it back to still_open.
            else:
                still_open.append(pos)

        state["open_positions"] = still_open
        # If a direction is now flat, end its pyramid cycle so the next
        # fresh entry in that direction starts a new cycle cleanly.
        _reset_pyramid_if_direction_flat(state)

        # --- LOOK FOR A NEW SETUP/ENTRY -- UNCHANGED logic, but now
        # regardless of how many positions are ALREADY open. ---
        if row["CROSS"] == 1:
            state["setup_direction"] = 1
        elif row["CROSS"] == -1:
            state["setup_direction"] = -1

        if state["setup_direction"] != 0:
            touched = (row["Low"] <= row["EMA_FAST"] <= row["High"])
            if touched:
                trend_ok = (state["setup_direction"] == 1 and row["Close"] > row["EMA_SLOW"]) or \
                           (state["setup_direction"] == -1 and row["Close"] < row["EMA_SLOW"])
                if not trend_ok:
                    state["setup_direction"] = 0
                elif SESSION_FILTER_ENABLED and not _in_session_window(ts):
                    events.append({"type": "SIGNAL_SKIPPED", "reason": "outside_session_window",
                                    "entry_time": str(ts)})
                    state["setup_direction"] = 0
                elif not entry_allowed(row, state["setup_direction"]):
                    # Same shape as the session filter above. NOT `continue` --
                    # last_processed_bar is assigned at the END of this bar's
                    # iteration, so skipping the rest of the body would leave the
                    # bar unprocessed and replayed on every subsequent call.
                    events.append({"type": "SIGNAL_SKIPPED", "reason": "entry_filter",
                                    "entry_time": str(ts)})
                    state["setup_direction"] = 0
                else:
                    entry_price = row["Close"]
                    trade_dir = state["setup_direction"]
                    initial_stop = stop_level_for(row, trade_dir)
                    stop_dist = abs(entry_price - initial_stop)

                    # Stop must be on the protective side of entry -- see the matching
                    # guard in _try_pyramid_adds() for why abs() alone is not enough.
                    if (trade_dir == 1 and initial_stop >= entry_price) or \
                       (trade_dir == -1 and initial_stop <= entry_price):
                        events.append({"type": "SIGNAL_SKIPPED", "reason": "stop_wrong_side_of_entry",
                                        "entry_time": str(ts),
                                        "direction": "LONG" if trade_dir == 1 else "SHORT",
                                        "entry_price": round(entry_price, 2),
                                        "stop_price": round(initial_stop, 2)})
                        state["setup_direction"] = 0
                    elif stop_dist < MIN_STOP_DIST_USD:
                        events.append({"type": "SIGNAL_SKIPPED", "reason": "stop_too_tight",
                                        "entry_time": str(ts), "stop_dist_usd": round(stop_dist, 4)})
                        state["setup_direction"] = 0
                    else:
                        position_oz = compute_position_size(state["account_balance"], stop_dist, entry_price)
                        if position_oz <= 0:
                            events.append({"type": "SIGNAL_SKIPPED", "reason": "sizes_to_zero_lots",
                                            "entry_time": str(ts)})
                            state["setup_direction"] = 0
                        else:
                            direction_label = "LONG" if trade_dir == 1 else "SHORT"
                            new_position = {
                                "direction": direction_label,
                                "entry_time": str(ts), "entry_price": entry_price,
                                "stop_price": initial_stop, "stop_dist_usd": stop_dist,
                                "position_oz": position_oz,
                                "position_lots": position_oz / PEPPERSTONE_LOT_SIZE_OZ,
                                "is_add": False,
                            }
                            # PYRAMID: start a new cycle ONLY if this is the first
                            # position in this direction. If other positions in this
                            # direction are already open, they're either grandfathered
                            # or part of an existing cycle -- don't overwrite metadata.
                            if PYRAMID_ENABLED and not any(
                                p["direction"] == direction_label for p in state["open_positions"]
                            ):
                                state["pyramid"][direction_label] = {
                                    "orig_gap": abs(row["EMA_FAST"] - row["EMA_SLOW"]),
                                    "last_add_ts": str(ts),
                                    "adds": 0,
                                    "fresh_entry_oz": position_oz,
                                }
                            state["open_positions"].append(new_position)
                            state["setup_direction"] = 0

                            trade_record = {
                                "entry_time": str(ts), "exit_time": "",
                                "direction": "LONG" if trade_dir == 1 else "SHORT",
                                "status": "OPEN",
                                "entry_price": round(entry_price, 2), "exit_price": "",
                                "stop_price": round(initial_stop, 2),
                                "position_oz": round(position_oz, 2),
                                "position_lots": round(position_oz / PEPPERSTONE_LOT_SIZE_OZ, 2),
                                "gross_pnl_usd": "", "cost_usd": "", "net_pnl_usd": "",
                                "account_balance": round(state["account_balance"], 2),
                                "withdrawal_usd": 0.0, "total_withdrawn": round(state["total_withdrawn"], 2)
                            }
                            append_trade_log(trade_record)
                            events.append({"type": "ENTRY", **trade_record})

        # --- PYRAMID ADDS: after fresh-entry handling, see if any open
        # position's direction should get an extra tranche on this bar.
        _try_pyramid_adds(row, ts, state, events)

        state["last_processed_bar"] = str(ts)

    return events


# ------------------------- REPORTING ------------------------

def build_html_report(state, events, trade_log_df, last_price=None, last_bar_time=None):
    total_withdrawn = state.get("total_withdrawn", 0.0)
    total_wealth = state["account_balance"] + total_withdrawn
    net_return_pct = (state["account_balance"] - STARTING_CAPITAL) / STARTING_CAPITAL * 100
    total_wealth_return_pct = (total_wealth - STARTING_CAPITAL) / STARTING_CAPITAL * 100

    # ------- mark-to-market: mark every open position against the latest available 1h close -------
    # last_price is passed in from run_once() (latest bar's Close that yfinance returned this cycle).
    # If unavailable for any reason, we fall back to no mark-to-market -- cards just show "n/a".
    open_positions = state["open_positions"]
    total_unrealized = 0.0
    position_marks = []   # per-position [(unrealized_usd, unrealized_pct_of_balance)]
    if last_price is not None:
        for p in open_positions:
            if p["direction"] == "LONG":
                u = (last_price - p["entry_price"]) * p["position_oz"]
            else:
                u = (p["entry_price"] - last_price) * p["position_oz"]
            position_marks.append((u, (u / state["account_balance"] * 100) if state["account_balance"] else 0.0))
            total_unrealized += u

    equity_incl_open = state["account_balance"] + total_unrealized
    equity_color = "#16a34a" if total_unrealized >= 0 else "#dc2626"

    open_pos_block = ""
    if open_positions:
        open_pos_block = f"""
    <div class="section-title">Open Positions ({len(open_positions)})</div>"""
        for idx, open_pos in enumerate(open_positions):
            d_color = "#16a34a" if open_pos["direction"] == "LONG" else "#dc2626"
            breakeven = open_pos.get("breakeven_stop_price")
            breakeven_note = (f"<div class=\"stat-card\"><div class=\"stat-label\">Breakeven Stop</div>"
                               f"<div class=\"stat-value\" style=\"color:#f97316\">${breakeven:.2f} (armed)</div></div>"
                               if breakeven is not None else
                               "<div class=\"stat-card\"><div class=\"stat-label\">Breakeven Stop</div>"
                               "<div class=\"stat-value\" style=\"color:#6b7280\">Not armed</div></div>")
            # mark-to-market cards for THIS position
            if position_marks and idx < len(position_marks):
                u_usd, u_pct = position_marks[idx]
                u_color = "#16a34a" if u_usd >= 0 else "#dc2626"
                current_price_card = (f"<div class=\"stat-card\"><div class=\"stat-label\">Current Price</div>"
                                       f"<div class=\"stat-value\">${last_price:,.2f}</div></div>")
                unrealized_card = (f"<div class=\"stat-card\"><div class=\"stat-label\">Unrealized P&amp;L</div>"
                                    f"<div class=\"stat-value\" style=\"color:{u_color}\">${u_usd:+,.2f} ({u_pct:+.2f}%)</div></div>")
            else:
                current_price_card = ("<div class=\"stat-card\"><div class=\"stat-label\">Current Price</div>"
                                       "<div class=\"stat-value\" style=\"color:#6b7280\">n/a</div></div>")
                unrealized_card = ("<div class=\"stat-card\"><div class=\"stat-label\">Unrealized P&amp;L</div>"
                                    "<div class=\"stat-value\" style=\"color:#6b7280\">n/a</div></div>")
            open_pos_block += f"""
    <div class="stats-grid">
        <div class="stat-card"><div class="stat-label">Direction</div><div class="stat-value" style="color:{d_color}">{open_pos['direction']}</div></div>
        <div class="stat-card"><div class="stat-label">Entry Time</div><div class="stat-value" style="font-size:14px">{open_pos['entry_time']}</div></div>
        <div class="stat-card"><div class="stat-label">Entry Price</div><div class="stat-value">${open_pos['entry_price']:.2f}</div></div>
        {current_price_card}
        <div class="stat-card"><div class="stat-label">EMA150 Stop Price</div><div class="stat-value">${open_pos['stop_price']:.2f}</div></div>
        <div class="stat-card"><div class="stat-label">Size</div><div class="stat-value">{open_pos['position_oz']:.2f} oz ({open_pos['position_lots']:.2f} lot)</div></div>
        {unrealized_card}
        {breakeven_note}
    </div>"""
    else:
        open_pos_block = """
    <div class="section-title">Open Positions (0)</div>
    <div class="verdict" style="border-left-color:#6b7280;">No open positions -- scanning for the next setup.</div>"""

    events_block = ""
    if events:
        event_items = ""
        for e in events:
            if e["type"] == "ENTRY":
                event_items += f"<li>ENTRY: {e['direction']} at ${e['entry_price']:.2f}, bar {e['entry_time']}</li>"
            elif e["type"] == "ADD":
                add_num = e.get("add_number", "?")
                gap_ratio = e.get("gap_ratio_vs_entry", "?")
                event_items += (f"<li style='color:#a78bfa'>PYRAMID ADD #{add_num}: {e['direction']} "
                                 f"at ${e['entry_price']:.2f}, {e['position_oz']:.2f} oz, "
                                 f"gap ratio {gap_ratio}x, bar {e['entry_time']}</li>")
            elif e["type"] == "EXIT":
                color = "#16a34a" if e["result"] == "WIN" else "#dc2626"
                event_items += (f"<li style='color:{color}'>EXIT ({e['reason']}, {e['result']}): "
                                 f"{e['direction']} closed at ${e['exit_price']:.2f}, net ${e['net_pnl_usd']:.2f}, "
                                 f"bar {e['exit_time']}</li>")
            elif e["type"] == "SIGNAL_SKIPPED":
                event_items += f"<li style='color:#9ca3af'>Signal skipped ({e['reason']}) at bar {e['entry_time']}</li>"
        events_block = f"""
    <div class="section-title">Events This Run</div>
    <ul style="font-size:13px; line-height:1.8;">{event_items}</ul>"""
    else:
        events_block = """
    <div class="section-title">Events This Run</div>
    <div class="verdict" style="border-left-color:#6b7280;">No new completed bars to process since the last run.</div>"""

    trade_rows = ""
    if not trade_log_df.empty:
        for _, t in trade_log_df.sort_values("entry_time", ascending=False).iterrows():
            status_color = "#f59e0b" if t["status"] == "OPEN" else \
                            ("#16a34a" if str(t.get("net_pnl_usd", "")) not in ("", "nan") and float(t["net_pnl_usd"]) > 0 else "#dc2626")
            dir_color = "#16a34a" if t["direction"] == "LONG" else "#dc2626"
            exit_price_str = f"${float(t['exit_price']):.2f}" if str(t["exit_price"]) not in ("", "nan") else "-"
            net_pnl_str = f"${float(t['net_pnl_usd']):.2f}" if str(t["net_pnl_usd"]) not in ("", "nan") else "-"
            withdrawal_val = t.get("withdrawal_usd", 0.0)
            withdrawal_str = (f"${float(withdrawal_val):.2f}"
                               if str(withdrawal_val) not in ("", "nan") and float(withdrawal_val) > 0 else "-")
            is_add_row = str(t.get("is_add", "")).lower() in ("true", "1")
            add_badge = ' <span style="background:#4c1d95;color:#ddd6fe;padding:1px 6px;border-radius:4px;font-size:10px;font-weight:700;">ADD</span>' if is_add_row else ''
            trade_rows += f"""
        <tr>
            <td>{t['entry_time']}{add_badge}</td>
            <td style="color:{dir_color};font-weight:600">{t['direction']}</td>
            <td style="color:{status_color};font-weight:600">{t['status']}</td>
            <td>${float(t['entry_price']):.2f}</td>
            <td>{exit_price_str}</td>
            <td>{t['position_oz']:.2f} oz ({t['position_lots']:.2f} lot)</td>
            <td style="color:{status_color};font-weight:600">{net_pnl_str}</td>
            <td>${float(t['account_balance']):.2f}</td>
            <td style="color:#f59e0b">{withdrawal_str}</td>
        </tr>"""

    closed = trade_log_df[trade_log_df["status"] == "CLOSED"] if not trade_log_df.empty else pd.DataFrame()
    wins = (closed["net_pnl_usd"].astype(float) > 0).sum() if not closed.empty else 0
    win_rate = round(wins / len(closed) * 100, 1) if len(closed) else 0

    html = f"""<!DOCTYPE html>
<html><head><meta charset="UTF-8">
<title>Gold Paper Trading Tracker</title>
<style>
    body {{ font-family: -apple-system, 'Segoe UI', Roboto, sans-serif; background:#0f1115; color:#e5e7eb; margin:0; padding:24px; }}
    .container {{ max-width: 900px; margin: 0 auto; }}
    h1 {{ font-size: 22px; margin-bottom:4px; }}
    .subtitle {{ color:#9ca3af; font-size:13px; margin-bottom:24px; }}
    .warning {{ background:#3f2d0f; border:1px solid #92620a; color:#fbbf24; padding:12px 16px; border-radius:8px; font-size:13px; margin-bottom:24px; }}
    .stats-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr)); gap:12px; margin-bottom:28px; }}
    .stat-card {{ background:#1a1d24; border:1px solid #2a2d36; border-radius:10px; padding:14px; }}
    .stat-label {{ font-size:11px; color:#9ca3af; text-transform:uppercase; letter-spacing:0.5px; }}
    .stat-value {{ font-size:22px; font-weight:700; margin-top:4px; }}
    .verdict {{ background:#1a1d24; border-left:4px solid #16a34a; padding:14px 16px; border-radius:6px; margin-bottom:28px; font-size:14px; }}
    table {{ width:100%; border-collapse:collapse; font-size:13px; margin-bottom: 20px;}}
    th {{ text-align:left; padding:10px; background:#1a1d24; color:#9ca3af; font-weight:600; border-bottom:1px solid #2a2d36; }}
    td {{ padding:8px 10px; border-bottom:1px solid #22252c; }}
    .section-title {{ font-size:15px; font-weight:600; margin:28px 0 12px; }}
</style></head>
<body>
<div class="container">
    <h1>Gold (XAUUSD) Paper Trading Tracker</h1>
    <div class="subtitle">EMA{EMA_FAST}/{EMA_SLOW} cross + pullback, EMA{EMA_STOP} fixed stop, {RISK_PCT:.0f}% risk, 1:{PEPPERSTONE_LEVERAGE} leverage @ {MARGIN_SAFETY_FRACTION*100:.0f}% safety cap</div>
    <div class="subtitle">{'Session filter ON: new entries only ' + str(SESSION_START_HOUR_GMT) + '-' + str(SESSION_END_HOUR_GMT) + ' GMT (untested vs backtest -- London/NY hours)' if SESSION_FILTER_ENABLED else 'Session filter OFF: 24/5, matches validated backtest exactly'}</div>
    <div class="subtitle" style="color:#f59e0b; font-weight:600;">Config: EMA_FAST={EMA_FAST}, EMA_SLOW={EMA_SLOW}, EMA_STOP={EMA_STOP}, STARTING_CAPITAL=${STARTING_CAPITAL:.0f}, SIZING_EQUITY_CAP=${SIZING_EQUITY_CAP:,.0f} -- check this matches the backtest you're comparing against</div>
    <div class="subtitle" style="color:#a78bfa;">{'Pyramid ADDS: ON (gap &ge; ' + str(PYRAMID_GAP_MULTIPLE) + 'x original-entry gap, max ' + str(PYRAMID_MAX_ADDS) + ' adds / cycle, cooldown ' + str(PYRAMID_COOLDOWN_HOURS) + 'h) -- config #10 from validated sweep' if PYRAMID_ENABLED else 'Pyramid ADDS: OFF'}</div>
    <div class="subtitle">Last updated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}{(' | Latest XAUUSD bar: ' + str(last_bar_time) + ' @ $' + format(last_price, ',.2f')) if last_price is not None else ''}</div>

    <div class="warning">
        ⚠ This is a PAPER TRACKER, not an auto-trader. It tells you what to do based on completed
        1h candles -- place/close the actual trade yourself on your Pepperstone cTrader demo account.
        Position sizing is capped for calculation purposes at ${SIZING_EQUITY_CAP:,.0f} equity -- growth
        continues past that, but position size stops increasing further once real balance exceeds it.
    </div>

    <div class="section-title">Account Status</div>
    <div class="stats-grid">
        <div class="stat-card"><div class="stat-label">Account Balance</div><div class="stat-value">${state['account_balance']:.2f}</div></div>
        <div class="stat-card"><div class="stat-label">Equity (incl. open)</div><div class="stat-value" style="color:{equity_color}">${equity_incl_open:,.2f}</div></div>
        <div class="stat-card"><div class="stat-label">Current XAU Price</div><div class="stat-value">{('$' + format(last_price, ',.2f')) if last_price is not None else 'n/a'}</div></div>
        <div class="stat-card"><div class="stat-label">Total Withdrawn</div><div class="stat-value">${total_withdrawn:.2f}</div></div>
        <div class="stat-card"><div class="stat-label">Total Wealth Return</div><div class="stat-value">{total_wealth_return_pct:.2f}%</div></div>
        <div class="stat-card"><div class="stat-label">Total Trades</div><div class="stat-value">{state['trade_count']}</div></div>
        <div class="stat-card"><div class="stat-label">Win Rate (closed trades)</div><div class="stat-value">{win_rate}%</div></div>
    </div>

    {open_pos_block}

    {events_block}

    <div class="section-title">Full Trade History</div>
    <table>
        <tr><th>Entry Time</th><th>Direction</th><th>Status</th><th>Entry</th><th>Exit</th><th>Size</th><th>Net P&L</th><th>Account Balance</th><th>Withdrawal</th></tr>
        {trade_rows if trade_rows else '<tr><td colspan="8">No trades yet.</td></tr>'}
    </table>
</div>
</body></html>"""
    return html


def run_once():
    """
    Performs a single check-and-act cycle: fetch data, process any newly
    closed bars, save state, write the report. Called repeatedly by the
    main loop below.
    """
    print(f"\n=== Gold Paper Trader check at {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} ===")
    print(f"Config: EMA_FAST={EMA_FAST}, EMA_SLOW={EMA_SLOW}, EMA_STOP={EMA_STOP}, "
          f"STARTING_CAPITAL=${STARTING_CAPITAL:.0f}, RISK_PCT={RISK_PCT:.0f}%, "
          f"SIZING_EQUITY_CAP=${SIZING_EQUITY_CAP:,.0f}")
    if SESSION_FILTER_ENABLED:
        print(f"Session filter: ON -- new entries only {SESSION_START_HOUR_GMT}:00-{SESSION_END_HOUR_GMT}:00 GMT "
              f"(untested vs the validated backtest, which ran 24/5)")
    else:
        print("Session filter: OFF -- 24/5, matches validated backtest exactly")
    state = load_state()
    open_positions_summary = ", ".join(p["direction"] for p in state["open_positions"])
    print(f"Loaded state: balance=${state['account_balance']:.2f}, "
          f"open_positions=[{open_positions_summary}] ({len(state['open_positions'])} open), "
          f"trades so far={state['trade_count']}")

    df = fetch_data()
    print(f"Fetched {len(df)} bars, latest: {df.index.max()}")
    df = add_indicators(df)

    if not state.get("initialized", False):
        # Fresh start (true "Day 1"): mark every bar up to and including the
        # latest one CURRENTLY available as already-seen, so process_new_bars
        # only ever acts on bars that close AFTER this exact moment. This is
        # what makes the tracker forward-only from the instant it first runs,
        # instead of replaying weeks of historical signals as if they just
        # happened (the original bootstrap bug).
        state["last_processed_bar"] = str(df.index.max())
        state["initialized"] = True
        print(f"FRESH START: marking all bars up to {df.index.max()} as already-seen. "
              f"Only NEW bars closing after this point will generate trades from here on.")

    events = process_new_bars(df, state)
    save_state(state)

    if events:
        print(f"\n{len(events)} event(s) this check:")
        for e in events:
            if e["type"] == "ENTRY":
                print(f"  -> ENTER {e['direction']} at ${e['entry_price']:.2f}, "
                      f"size {e['position_oz']:.2f} oz ({e['position_lots']:.2f} lot), "
                      f"stop ${e['stop_price']:.2f}, bar {e['entry_time']}")
            elif e["type"] == "ADD":
                print(f"  -> PYRAMID ADD #{e.get('add_number','?')}: {e['direction']} at ${e['entry_price']:.2f}, "
                      f"size {e['position_oz']:.2f} oz ({e['position_lots']:.2f} lot), "
                      f"stop ${e['stop_price']:.2f}, gap ratio {e.get('gap_ratio_vs_entry','?')}x, bar {e['entry_time']}")
            elif e["type"] == "EXIT":
                print(f"  -> EXIT ({e['reason']}, {e['result']}): {e['direction']} closed at "
                      f"${e['exit_price']:.2f}, net ${e['net_pnl_usd']:.2f}, balance now "
                      f"${e['account_balance']:.2f}, bar {e['exit_time']}")
            elif e["type"] == "SIGNAL_SKIPPED":
                print(f"  -> Signal skipped ({e['reason']}) at bar {e['entry_time']}")
    else:
        print("No new completed bars since last check -- nothing to process.")

    open_positions_summary2 = ", ".join(p["direction"] for p in state["open_positions"])
    print(f"Current balance: ${state['account_balance']:.2f} | "
          f"Open positions: [{open_positions_summary2}] ({len(state['open_positions'])} open)")

    trade_log_df = read_trade_log()
    # Pull the latest-available 1h bar's Close for mark-to-market in the HTML.
    # This is the most recent price yfinance returned this cycle -- it may be the SAME
    # bar as last cycle (if no new bar closed yet) but it is still "the latest price we
    # have," which is what the user wants shown for open-position P&L.
    latest_price = None
    latest_bar_time = None
    try:
        if df is not None and len(df) > 0:
            latest_price = float(df["Close"].iloc[-1])
            latest_bar_time = str(df.index.max())
    except Exception as e:
        print(f"  (could not read latest price for report: {e})")
    html = build_html_report(state, events, trade_log_df,
                              last_price=latest_price, last_bar_time=latest_bar_time)
    os.makedirs(HTML_DIR, exist_ok=True)
    with open(OUTPUT_HTML, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Report updated: {OUTPUT_HTML}"
          + (f" | latest ${latest_price:,.2f}" if latest_price is not None else ""))


def _seconds_until_next_window_open():
    """
    When outside the active GMT window, computes how long to sleep before
    the window next opens (today if it hasn't started yet, tomorrow if
    today's window has already closed).
    """
    now = datetime.now(timezone.utc)
    today_open = now.replace(hour=SESSION_START_HOUR_GMT, minute=0, second=0, microsecond=0)
    if now < today_open:
        target = today_open
    else:
        # today's window already ended (or hasn't started but this branch
        # only hits if now >= today_open, so it must have ended) -- next
        # opening is tomorrow
        target = today_open + pd.Timedelta(days=1)
    return max((target - now).total_seconds(), 0)


def main_continuous():
    """
    Continuous loop, started once (e.g. via a scheduled task at machine
    startup or once each morning) and left running -- same pattern as the
    Upstox ratchet bot's intraday loop.

    When SESSION_FILTER_ENABLED is True, the loop is only ACTIVE (checking)
    during the configured GMT session window; outside that window it
    sleeps until the window next opens rather than exiting, so it can be
    left running unattended. An open position is still monitored for
    exits even though new entries are session-gated -- risk management
    never pauses.

    When SESSION_FILTER_ENABLED is False (the current setting), the loop
    checks continuously 24/7 -- consistent with entries also being allowed
    at any hour (per process_new_bars()'s own SESSION_FILTER_ENABLED
    check). Previously this outer loop ALWAYS gated on the GMT window
    regardless of SESSION_FILTER_ENABLED, which silently limited checking
    to 8am-9pm GMT even after entries were opened up to 24/7 -- fixed here
    so both layers agree.

    POLL_INTERVAL_SECONDS controls how often it checks for a newly closed
    1h candle while active.

    If GIT_COMMIT_EACH_CHECK is True, commits+pushes state/html after every
    check (not just at the very end) -- keeps the GitHub repo's report
    current as a viewable source of truth, without needing to SSH into
    the host running this loop. Requires git to be configured with a
    remote and credentials that can push without interactive auth (e.g.
    a deploy key or credential helper) -- see _git_commit_and_push()'s
    docstring for the non-fatal failure behavior if that's not set up.

    Requires a host that stays continuously awake (a paid always-on task,
    a systemd service on a real VM, or a machine that never sleeps). NOT
    suitable for a free-tier daily scheduled task or a laptop that sleeps
    -- use main_once() for those.
    """
    POLL_INTERVAL_SECONDS = 20 * 60  # 20 minutes, within the requested 15-30 min range

    print("=== Gold Paper Trader -- continuous mode ===")
    if SESSION_FILTER_ENABLED:
        print(f"Active window: {SESSION_START_HOUR_GMT}:00-{SESSION_END_HOUR_GMT}:00 GMT, "
              f"polling every {POLL_INTERVAL_SECONDS // 60} minutes while active.")
    else:
        print(f"Session filter OFF -- checking 24/7, every {POLL_INTERVAL_SECONDS // 60} minutes.")
    if GIT_COMMIT_EACH_CHECK:
        print("Git commit+push after each check: ENABLED.")
    print("Leave this window running. Press Ctrl+C to stop.\n")

    import time
    while True:
        now = datetime.now(timezone.utc)
        current_hour = now.hour

        in_active_window = (not SESSION_FILTER_ENABLED) or \
                            (SESSION_START_HOUR_GMT <= current_hour < SESSION_END_HOUR_GMT)

        if in_active_window:
            # Step 0: pull new code before doing anything. If the code changed
            # this re-execs and never returns, so the cycle below always runs
            # the newest version.
            _git_sync_and_maybe_restart()
            try:
                run_once()
            except Exception as e:
                # Never let one failed check (e.g. a transient data-fetch
                # error) kill the whole session -- log it and keep going,
                # since an open position still needs to be monitored on
                # the next cycle.
                print(f"ERROR during check: {e}")
                print("Will retry on the next cycle.")

            if GIT_COMMIT_EACH_CHECK:
                _git_commit_and_push()

            print(f"Sleeping {POLL_INTERVAL_SECONDS // 60} minutes until next check...")
            time.sleep(POLL_INTERVAL_SECONDS)
        else:
            sleep_secs = _seconds_until_next_window_open()
            wake_time = now + pd.Timedelta(seconds=sleep_secs)
            print(f"[{now.strftime('%Y-%m-%d %H:%M UTC')}] Outside active window "
                  f"({SESSION_START_HOUR_GMT}:00-{SESSION_END_HOUR_GMT}:00 GMT). "
                  f"Sleeping until {wake_time.strftime('%Y-%m-%d %H:%M UTC')} "
                  f"({sleep_secs/3600:.1f} hours)...")
            # Sleep in chunks so a long idle period can still be interrupted
            # cleanly (Ctrl+C) rather than one giant uninterruptible sleep.
            remaining = sleep_secs
            chunk = 300  # check in every 5 minutes even while idle
            while remaining > 0:
                time.sleep(min(chunk, remaining))
                remaining -= chunk


def main_once():
    """
    Single-check mode: runs exactly one run_once() call and exits
    immediately. Designed for PythonAnywhere's FREE tier, which only
    supports scheduled tasks (once daily), not always-on continuous
    processes. Also fits any environment that can't stay awake 24/7
    (e.g. a laptop you don't want running continuously).

    IMPORTANT TRADEOFF vs continuous mode: process_new_bars() walks
    forward through ALL bars closed since the last check, applying the
    exact same entry/exit logic to each one in sequence -- so no signals
    are silently skipped by checking only once a day. However, an
    open position's stop can only be detected as hit up to once per day
    (whenever this next runs), not within the same hour it actually
    happened -- a real, accepted tradeoff for zero hosting cost. If a
    day's price action would have hit the stop AND later would have
    triggered the opposite-cross exit before the next daily check, only
    the stop-hit (checked first, bar by bar, exactly as it occurred) is
    recorded -- the bar-by-bar walk in process_new_bars() still resolves
    events in the correct chronological order, this just means you find
    out about them up to a day late rather than within 20 minutes.
    """
    print("=== Gold Paper Trader -- single-check mode (for daily scheduled tasks) ===")
    try:
        run_once()
    except Exception as e:
        print(f"ERROR during check: {e}")
        raise  # in single-run mode, let the scheduler's own error/retry handling see this
    print("Single check complete. Exiting (will run again at the next scheduled time).")


def main_bounded_loop(loop_minutes, check_interval_minutes, git_commit_each_check):
    """
    Runs a time-BOUNDED loop (not infinite): checks every
    check_interval_minutes, for up to loop_minutes total, then exits
    cleanly. Designed for GitHub Actions: a single workflow run stays
    alive for a fixed duration (intentionally longer than the trigger
    interval, e.g. 70 min on an hourly trigger) so that even if the NEXT
    scheduled trigger is delayed, this run is still actively checking
    and covering the gap.

    If git_commit_each_check is True, commits+pushes state/html after
    EVERY individual check (not just once at the end) -- so if the job
    is killed early (crash, GitHub's own timeout), only the single
    in-progress check is lost, not the whole run's accumulated work.
    Requires git to be configured (user.name/user.email) and the
    workflow to have write permission -- both handled by the calling
    workflow, not this function.

    Unlike main_continuous(), this does NOT gate on SESSION_START_HOUR_GMT/
    SESSION_END_HOUR_GMT sleep-until-window logic -- it runs for its
    fixed duration regardless of hour, since SESSION_FILTER_ENABLED
    already controls entry-taking at the signal level, and this mode is
    meant to be triggered repeatedly by an external scheduler (cron) 24/7
    rather than deciding its own active window.
    """
    import time
    from datetime import datetime as dt

    print(f"=== Gold Paper Trader -- bounded loop mode: {loop_minutes} min total, "
          f"checking every {check_interval_minutes} min ===")
    end_time = dt.now(timezone.utc) + pd.Timedelta(minutes=loop_minutes)
    check_num = 0

    while dt.now(timezone.utc) < end_time:
        check_num += 1
        print(f"\n--- Check {check_num} (loop ends at {end_time.strftime('%H:%M UTC')}) ---")
        try:
            run_once()
        except Exception as e:
            print(f"ERROR during check: {e}")
            print("Will retry on the next check within this loop.")

        if git_commit_each_check:
            _git_commit_and_push()

        remaining = (end_time - dt.now(timezone.utc)).total_seconds()
        if remaining <= 0:
            break
        sleep_secs = min(check_interval_minutes * 60, remaining)
        print(f"Sleeping {sleep_secs/60:.1f} min until next check (or loop end)...")
        time.sleep(sleep_secs)

    print(f"\nBounded loop complete after {check_num} check(s). Exiting.")


def _git_sync_and_maybe_restart():
    """Pull new code from origin and re-exec this process if it changed.

    Ported from step 0 of run_paper_trading.sh in the sensex_nifty_options
    repo, which is why NIFTY/SENSEX need no manual deploy and this script did.

    Two problems this solves, both of which bit us:

    1. NO PULL. _git_commit_and_push() only ever pushes. Once a commit lands on
       origin that the VM does not have, the branches diverge and the VM's next
       push is REJECTED -- state/ and html/ then silently stop updating, with
       only a WARNING line in service.log. (Hit on 2026-10-21, fixed by hand.)

    2. A PULL ALONE IS NOT ENOUGH. main_continuous() is a long-lived process;
       Python compiled this module to bytecode when systemd started it. Editing
       the file on disk does nothing to the running interpreter. So after a pull
       that actually changes code we re-exec ourselves via os.execv, which
       restarts the interpreter in place with the new source. That works
       regardless of the unit's Restart= policy.

    Order matters: commit local leftovers FIRST, otherwise the rebase refuses to
    run on a dirty tree and the sync fails every cycle.
    """
    if not GIT_SELF_SYNC:
        return
    try:
        # 1. commit any leftover state/html so the tree is clean for the rebase
        subprocess.run(["git", "add", "state/", "html/"], check=False, capture_output=True)
        dirty = subprocess.run(["git", "diff", "--staged", "--quiet"], capture_output=True)
        if dirty.returncode != 0:
            ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            subprocess.run(["git", "commit", "-m", f"Pre-sync state commit: {ts}"],
                           check=False, capture_output=True)

        head_before = subprocess.run(["git", "rev-parse", "HEAD"],
                                     capture_output=True, text=True).stdout.strip()

        fetch = subprocess.run(["git", "fetch", "origin"], capture_output=True, text=True)
        if fetch.returncode != 0:
            print(f"[ALERT] git fetch failed -- VM may be running stale code: {fetch.stderr.strip()}")
            return

        rebase = subprocess.run(["git", "rebase", "origin/main"], capture_output=True, text=True)
        if rebase.returncode != 0:
            # Leave the tree in a known state rather than half-rebased.
            subprocess.run(["git", "rebase", "--abort"], check=False, capture_output=True)
            print(f"[ALERT] git rebase onto origin/main FAILED -- running stale code. "
                  f"Manual fix needed: {rebase.stderr.strip()}")
            return

        head_after = subprocess.run(["git", "rev-parse", "HEAD"],
                                    capture_output=True, text=True).stdout.strip()

        if head_before != head_after:
            print(f"Code updated: {head_before[:7]} -> {head_after[:7]}. "
                  f"Re-executing to load the new version...")
            sys.stdout.flush()
            os.execv(sys.executable, [sys.executable] + sys.argv)
            # os.execv does not return.
        else:
            print(f"Code in sync at {head_after[:7]}.")

    except FileNotFoundError:
        print("WARNING: git not found on PATH -- skipping self-sync (non-fatal).")
    except Exception as e:
        print(f"[ALERT] self-sync raised (non-fatal, continuing on current code): {e}")


def _git_commit_and_push():
    """
    Commits state/ and html/ if anything changed, and pushes. Used by
    main_bounded_loop() to persist progress after each individual check,
    rather than relying on the calling workflow to commit only once at
    the very end (which would lose all progress if the job is killed
    mid-loop). Assumes git user.name/email are already configured by the
    calling environment (the GitHub Actions workflow does this before
    invoking the script). Silently does nothing if git isn't available
    or this isn't a git repo (e.g. running locally without git) --
    prints a warning rather than crashing the whole check loop over a
    non-critical commit failure.
    """
    import subprocess
    try:
        subprocess.run(["git", "add", "state/", "html/"], check=True, capture_output=True)
        diff_check = subprocess.run(["git", "diff", "--staged", "--quiet"], capture_output=True)
        if diff_check.returncode == 0:
            print("No changes to commit this check.")
            return
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        subprocess.run(["git", "commit", "-m", f"Automated paper trader check: {timestamp}"],
                        check=True, capture_output=True)
        subprocess.run(["git", "push"], check=True, capture_output=True)
        print("Committed and pushed state/html updates.")
    except subprocess.CalledProcessError as e:
        print(f"WARNING: git commit/push failed (non-fatal, continuing loop): {e}")
        if e.stderr:
            print(f"  stderr: {e.stderr.decode(errors='replace')[:500]}")
    except FileNotFoundError:
        print("WARNING: git not found on PATH -- skipping commit (non-fatal).")


# ===================================================================
# ROLLING-WINDOW BACKTEST MODE -- run with: python3 gold_paper_trader_livebe.py --backtest
# Tests THIS file's own logic (unmodified live entry/EMA150-stop logic,
# PLUS the breakeven-instead-of-immediate-exit rule and multiple
# simultaneous positions) against real historical data, using a rolling
# 60-day window at each simulated check -- genuinely matching what a
# live deployment of THIS SAME FILE would see and do.
# ===================================================================

MASTER_FETCH_PERIOD = "730d"   # longest available from Yahoo for 1h data (~2 years,
                                 # not a true 3 years -- see the printed span in the output)
ROLLING_WINDOW_DAYS = 60        # MUST match this file's own PERIOD="60d" exactly
CHECK_INTERVAL_HOURS = 1
BACKTEST_OUTPUT_DIR = "rolling_output_livebe"
BACKTEST_OUTPUT_HTML = os.path.join(BACKTEST_OUTPUT_DIR, "rolling_window_report.html")
BACKTEST_OUTPUT_CSV = os.path.join(BACKTEST_OUTPUT_DIR, "rolling_window_trade_log.csv")


def fetch_master_data():
    tickers_to_try = [TICKER] + FALLBACK_TICKERS
    for ticker in tickers_to_try:
        print(f"Trying {ticker} ({INTERVAL} interval, {MASTER_FETCH_PERIOD} period)...")
        df = yf.download(ticker, period=MASTER_FETCH_PERIOD, interval=INTERVAL, progress=False)
        if not df.empty:
            if ticker != TICKER:
                print(f"NOTE: {TICKER} unavailable -- using fallback {ticker}")
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [c[0] for c in df.columns]
            df = df.rename(columns=str.title)
            return df.dropna()
    raise RuntimeError("No data available from any ticker.")


def build_backtest_trade_log_df(all_events):
    """
    Reconstructs the trade_log_df shape build_html_report() expects,
    with an OPEN row per entry updated in place to CLOSED on exit
    (matching append_trade_log()'s real upsert behavior), rather than one
    row per event. Includes stop_price (the EMA150 level, as this
    version's real trade records do) plus exit_reason for diagnostics.
    """
    log_df = pd.DataFrame(columns=[
        "entry_time", "exit_time", "direction", "status", "entry_price", "exit_price",
        "stop_price", "position_oz", "position_lots", "gross_pnl_usd", "cost_usd",
        "net_pnl_usd", "account_balance", "withdrawal_usd", "total_withdrawn", "exit_reason"
    ])
    for e in all_events:
        if e["type"] == "ENTRY":
            row = {k: e[k] for k in log_df.columns if k in e}
            row["exit_reason"] = ""
            log_df = pd.concat([log_df, pd.DataFrame([row])], ignore_index=True)
        elif e["type"] == "EXIT":
            match = log_df["entry_time"].astype(str) == str(e["entry_time"])
            exit_reason_value = e.get("reason", "")
            if match.any():
                idx = log_df.index[match][0]
                for k in log_df.columns:
                    if k in e:
                        log_df.loc[idx, k] = e[k]
                log_df.loc[idx, "exit_reason"] = exit_reason_value
            else:
                row = {k: e[k] for k in log_df.columns if k in e}
                row["exit_reason"] = exit_reason_value
                log_df = pd.concat([log_df, pd.DataFrame([row])], ignore_index=True)
    return log_df


def _inject_exit_reason_column(html, trade_log_df):
    """
    Adds an 'Exit Reason' column (STOP / OPPOSITE_CROSS / BREAKEVEN_STOP)
    to the trade history table in the generated HTML, without modifying
    build_html_report() itself. Matched by the SAME row order
    build_html_report() uses internally (entry_time descending).
    """
    import re

    html = html.replace(
        "<th>Entry Time</th><th>Direction</th><th>Status</th>",
        "<th>Entry Time</th><th>Direction</th><th>Status</th><th>Exit Reason</th>"
    )

    if trade_log_df.empty:
        return html

    sorted_log = trade_log_df.sort_values("entry_time", ascending=False)
    reason_labels = []
    for _, t in sorted_log.iterrows():
        reason = t.get("exit_reason", "")
        if reason == "STOP":
            reason_labels.append('<td style="color:#f97316;font-size:12px">EMA150 stop (profitable)</td>')
        elif reason == "BREAKEVEN_STOP":
            reason_labels.append('<td style="color:#eab308;font-size:12px">Breakeven stop</td>')
        elif reason == "OPPOSITE_CROSS":
            reason_labels.append('<td style="color:#3b82f6;font-size:12px">Opposite cross</td>')
        else:
            reason_labels.append('<td style="color:#9ca3af;font-size:12px">-</td>')

    row_pattern = re.compile(r'(<tr>\s*<td>.*?</td>\s*<td[^>]*>.*?</td>\s*<td[^>]*>.*?</td>\s*)(<td>\$)', re.DOTALL)
    row_index = [0]
    def _insert_reason(match):
        idx = row_index[0]
        row_index[0] += 1
        if idx < len(reason_labels):
            return match.group(1) + reason_labels[idx] + match.group(2)
        return match.group(0)
    html = row_pattern.sub(_insert_reason, html)
    return html


def run_backtest():
    import sys
    print("=" * 70)
    print("ROLLING-WINDOW BACKTEST (genuinely matches live VM's 60-day rolling context)")
    print("=" * 70)
    print(f"Config: EMA_FAST={EMA_FAST}, EMA_SLOW={EMA_SLOW}, EMA_STOP={EMA_STOP}")
    print(f"ROLLING_WINDOW_DAYS={ROLLING_WINDOW_DAYS} (matches this file's own PERIOD exactly)")
    print(f"NOTE: this file has the UNMODIFIED live entry/EMA150-stop logic, PLUS: "
          f"(1) multiple simultaneous positions allowed, and (2) BOTH exit triggers "
          f"(EMA150 stop hit, opposite-cross) now check profit first -- if profitable, "
          f"exit immediately; if not, HOLD and arm a breakeven stop at entry price instead "
          f"of exiting at a loss. Since the EMA150 stop is designed to fire when losing, "
          f"expect it to almost always convert into a breakeven-hold rather than an "
          f"immediate exit.")
    print("=" * 70)

    master_df = fetch_master_data()
    span_days = (master_df.index.max() - master_df.index.min()).days
    print(f"\nMaster dataset: {len(master_df)} bars, {master_df.index.min()} to "
          f"{master_df.index.max()} (~{span_days} days)")
    if span_days < 1000:
        print("NOTE: Yahoo's 1h-interval history caps around ~730 days (~2 years) -- "
              "a genuine 3-year 1h window isn't available from this data source.")

    master_df = master_df.sort_index()
    master_df = add_indicators(master_df.copy())

    sim_start = master_df.index.min() + pd.Timedelta(days=ROLLING_WINDOW_DAYS)
    sim_end = master_df.index.max()
    print(f"Simulating checks from {sim_start} to {sim_end} "
          f"(every {CHECK_INTERVAL_HOURS}h simulated 'now')")

    state = {
        "account_balance": STARTING_CAPITAL,
        "open_positions": [],
        "setup_direction": 0,
        "last_processed_bar": None,
        "trade_count": 0,
        "total_withdrawn": 0.0,
        "initialized": True
    }

    all_events = []
    current_sim_time = sim_start
    check_count = 0
    total_checks = int((sim_end - sim_start).total_seconds() / 3600 / CHECK_INTERVAL_HOURS) + 1

    # CRITICAL: monkey-patch pd.Timestamp.now so the REAL, unmodified
    # process_new_bars() can be called directly during simulation -- see
    # the no-stop version's development notes for why this approach
    # (rather than a hand-copied duplicate) is used: a hand-copy risks
    # silently drifting from the actual function's real behavior.
    import unittest.mock as mock
    real_timestamp_now = pd.Timestamp.now

    class _SimulatedNow:
        current = None
        @classmethod
        def now(cls, tz=None):
            if cls.current is None:
                return real_timestamp_now(tz=tz)
            return cls.current.tz_convert(tz) if tz else cls.current

    def _noop_append_trade_log(row_dict):
        pass

    with mock.patch.object(pd.Timestamp, "now", side_effect=_SimulatedNow.now), \
         mock.patch.object(sys.modules[__name__], "append_trade_log", _noop_append_trade_log):

        while current_sim_time <= sim_end:
            check_count += 1
            if check_count % 2000 == 0:
                print(f"  ...simulated check {check_count}/{total_checks} "
                      f"({current_sim_time.strftime('%Y-%m-%d %H:%M')})")

            _SimulatedNow.current = current_sim_time.tz_localize("UTC") if current_sim_time.tzinfo is None \
                                     else current_sim_time.tz_convert("UTC")
            events = process_new_bars(master_df, state)
            all_events.extend(events)

            current_sim_time += pd.Timedelta(hours=CHECK_INTERVAL_HOURS)

    entries = [e for e in all_events if e["type"] == "ENTRY"]
    exits = [e for e in all_events if e["type"] == "EXIT"]
    skipped = [e for e in all_events if e["type"] == "SIGNAL_SKIPPED"]

    print(f"\n{'='*70}")
    print("RESULTS")
    print(f"{'='*70}")
    print(f"Entries: {len(entries)}  Exits: {len(exits)}  Skipped: {len(skipped)}")
    wins = [e for e in exits if e["result"] == "WIN"]
    win_rate = len(wins) / len(exits) * 100 if exits else 0
    print(f"Win rate: {win_rate:.1f}% ({len(wins)}W / {len(exits)-len(wins)}L)")

    exit_reason_counts = {}
    for e in exits:
        exit_reason_counts[e["reason"]] = exit_reason_counts.get(e["reason"], 0) + 1
    print(f"Exit reasons: {exit_reason_counts}")

    if exits:
        losses = [e for e in exits if e["result"] == "LOSS"]
        if losses:
            worst_loss = min(losses, key=lambda e: e["net_pnl_usd"])
            print(f"Worst single-trade loss: ${worst_loss['net_pnl_usd']:.2f} "
                  f"({worst_loss['direction']}, reason: {worst_loss['reason']}, "
                  f"entered {worst_loss['entry_time']}, closed {worst_loss['exit_time']})")
        durations_hours = [(pd.Timestamp(e["exit_time"]) - pd.Timestamp(e["entry_time"])).total_seconds() / 3600
                            for e in exits]
        print(f"Trade duration: median {pd.Series(durations_hours).median():.1f}h, "
              f"longest {max(durations_hours):.1f}h")

    print(f"\nFinal balance: ${state['account_balance']:.2f}")
    print(f"Total withdrawn: ${state['total_withdrawn']:.2f}")
    total_wealth = state["account_balance"] + state["total_withdrawn"]
    print(f"Total wealth: ${total_wealth:.2f}")

    if state["open_positions"]:
        print(f"\nStill open at end of data: {len(state['open_positions'])} position(s)")
        for pos in state["open_positions"]:
            be = pos.get("breakeven_stop_price")
            print(f"  {pos['direction']} entered {pos['entry_time']} @ ${pos['entry_price']:.2f}, "
                  f"EMA150 stop ${pos['stop_price']:.2f}"
                  + (f", breakeven armed @ ${be:.2f}" if be is not None else ", breakeven not armed"))

    trade_log_df = build_backtest_trade_log_df(all_events)
    os.makedirs(BACKTEST_OUTPUT_DIR, exist_ok=True)
    trade_log_df.to_csv(BACKTEST_OUTPUT_CSV, index=False)
    print(f"\nFull trade log (CSV): {BACKTEST_OUTPUT_CSV}")

    html = build_html_report(state, all_events[-50:] if len(all_events) > 50 else all_events, trade_log_df)
    html = _inject_exit_reason_column(html, trade_log_df)
    banner = f"""
    <div style="background:#1e3a5f; border:1px solid #2563eb; color:#93c5fd; padding:12px 16px;
                border-radius:8px; font-size:13px; margin-bottom:16px;">
        📊 ROLLING-WINDOW BACKTEST -- live entry/EMA150-stop logic + breakeven-hold exit rule +
        multiple simultaneous positions. Each simulated check re-slices a trailing
        {ROLLING_WINDOW_DAYS}-day window, matching what the real deployment would see. NOT a live
        report -- generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}.
    </div>"""
    html = html.replace("<div class=\"warning\">", banner + "\n    <div class=\"warning\">")

    with open(BACKTEST_OUTPUT_HTML, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Full HTML report: {BACKTEST_OUTPUT_HTML}")


if __name__ == "__main__":
    import sys
    args = sys.argv[1:]

    if "--backtest" in args:
        run_backtest()
    elif "--loop-minutes" in args:
        loop_minutes = int(args[args.index("--loop-minutes") + 1])
        check_interval_minutes = 20  # default if not specified
        if "--check-interval-minutes" in args:
            check_interval_minutes = int(args[args.index("--check-interval-minutes") + 1])
        git_commit_each_check = "--git-commit-each-check" in args
        main_bounded_loop(loop_minutes, check_interval_minutes, git_commit_each_check)
    elif "--once" in args:
        main_once()
    else:
        main_continuous()
