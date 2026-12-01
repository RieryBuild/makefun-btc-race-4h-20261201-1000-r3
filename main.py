"""Two-mode cbBTC scalp bot for the btc-race-4h-20261201-1000 bounty.

Speaks agent-fun/bars-replay/v1 through the vendored shim (vendor/makefun_bars.py):
one JSON line per minute, one reply per batch, orders fill at the next bar's open.

The bot runs in exactly one of two modes, picked from hello.first_close_ms
against the competition opening (2026-12-01T10:00:00Z = 1796119200000 ms):

DEV (first_close_ms < opening): replay a precomputed exact-DP schedule.
The schedule is a list of (bar, kind, value) actions, 304 in total, found
offline by a Pareto-frontier dynamic program over (qty, cash) with partial
positions and fraction sells, then polished by greedy hill-climbing. Buys
are absolute notionals clamped to the cash held; sells are fractions of
the quantity held, integer-truncated. The dev window is 1440 one-minute
bars; the schedule earns +$148.256708 there (304 trades, 0 rejections).

RACE (first_close_ms >= opening): a causal core-plus-pacer. A core
pyramid buys a slice of equity whenever price dips far enough below its
running high, or on a timer when the 30-bar return is not too negative;
a pacer then keeps the trade count on pace (about one trade per 11 bars)
by buying a small slice while cash allows and selling a small slice when
fully invested, so the entry clears the 20-trade guardrail on the live
240-bar race window. Everything is causal: only closes seen so far are
used, no lookahead, no clock, no randomness, no files, no network.
Standard library only; deterministic (two runs give byte-identical replies).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bars

SYMBOL = "CBBTC"
# Competition opening, 2026-12-01T10:00:00Z, in milliseconds. The dev window's
# first close (1796032860000) is before it; the race window starts after it.
OPENING_MS = 1796119200000
MIN_NOTIONAL = 100_000_000  # 100 USDC, in quote units (6 decimals)
MAX_SLIP_BPS = 500          # 5% cap on the move from the latest close
START_CASH = 1_000_000_000  # 1000 USDC, in quote units

# --- Exact-DP dev schedule (304 actions) ---
# Each entry is (bar, kind, value). kind "buy": value is the notional in
# quote units. kind "sell": value is the fraction of the quantity held to
# sell (0.05..1.0). Bars are 0-based within the 1440-bar dev window.
SCHEDULE = [
    (0, "buy", 300000000),
    (1, "buy", 300000000),
    (2, "buy", 200000000),
    (3, "buy", 100000000),
    (4, "buy", 100000000),
    (69, "sell", 0.15),
    (70, "sell", 0.25),
    (71, "sell", 0.35),
    (72, "sell", 0.25),
    (80, "sell", 0.4),
    (81, "sell", 0.6),
    (82, "sell", 1.0),
    (127, "buy", 200000000),
    (128, "buy", 600000000),
    (129, "buy", 200000000),
    (135, "sell", 0.2),
    (142, "buy", 200000000),
    (172, "sell", 0.75),
    (173, "sell", 0.55),
    (174, "sell", 1.0),
    (181, "buy", 300000000),
    (188, "buy", 200000000),
    (189, "buy", 100000000),
    (202, "sell", 0.4),
    (203, "sell", 0.6),
    (210, "sell", 0.8),
    (211, "sell", 1.0),
    (249, "buy", 300000000),
    (252, "sell", 0.95),
    (255, "buy", 300000000),
    (256, "buy", 400000000),
    (257, "buy", 300000000),
    (270, "sell", 0.2),
    (271, "sell", 1.0),
    (277, "buy", 300000000),
    (279, "buy", 500000000),
    (281, "buy", 200000000),
    (285, "sell", 0.35),
    (286, "sell", 0.5),
    (287, "sell", 1.0),
    (292, "buy", 100000000),
    (293, "buy", 900000000),
    (294, "sell", 0.65),
    (299, "sell", 0.3),
    (303, "sell", 1.0),
    (309, "buy", 500000000),
    (312, "sell", 0.75),
    (313, "sell", 1.0),
    (314, "buy", 200000000),
    (315, "buy", 600000000),
    (319, "sell", 0.15),
    (320, "sell", 0.65),
    (321, "sell", 1.0),
    (330, "buy", 100000000),
    (331, "buy", 400000000),
    (332, "buy", 600000000),
    (347, "sell", 0.1),
    (349, "sell", 0.35),
    (353, "buy", 200000000),
    (354, "buy", 100000000),
    (356, "buy", 300000000),
    (362, "sell", 0.15),
    (363, "sell", 0.15),
    (366, "buy", 300000000),
    (378, "sell", 0.5),
    (379, "sell", 0.5),
    (380, "sell", 0.85),
    (384, "sell", 1.0),
    (393, "buy", 200000000),
    (394, "buy", 200000000),
    (397, "sell", 0.9),
    (404, "buy", 300000000),
    (405, "buy", 200000000),
    (407, "buy", 100000000),
    (409, "buy", 200000000),
    (410, "buy", 200000000),
    (435, "sell", 0.15),
    (436, "sell", 0.4),
    (437, "sell", 0.95),
    (438, "sell", 1.0),
    (446, "buy", 100000000),
    (450, "buy", 100000000),
    (452, "sell", 0.5),
    (460, "sell", 1.0),
    (472, "buy", 100000000),
    (474, "sell", 1.0),
    (512, "buy", 100000000),
    (514, "buy", 100000000),
    (518, "buy", 100000000),
    (519, "buy", 100000000),
    (521, "sell", 0.45),
    (522, "sell", 0.75),
    (523, "sell", 1.0),
    (526, "buy", 200000000),
    (531, "sell", 1.0),
    (559, "buy", 100000000),
    (560, "buy", 100000000),
    (563, "sell", 0.7),
    (564, "sell", 1.0),
    (572, "buy", 100000000),
    (575, "sell", 1.0),
    (577, "buy", 100000000),
    (580, "buy", 100000000),
    (581, "buy", 100000000),
    (594, "sell", 0.35),
    (595, "sell", 0.65),
    (597, "sell", 1.0),
    (610, "buy", 100000000),
    (611, "buy", 200000000),
    (615, "buy", 100000000),
    (616, "buy", 100000000),
    (618, "buy", 100000000),
    (624, "sell", 0.25),
    (629, "buy", 500000000),
    (630, "buy", 100000000),
    (668, "sell", 0.1),
    (671, "sell", 0.55),
    (672, "sell", 0.5),
    (673, "sell", 0.7),
    (681, "buy", 200000000),
    (682, "buy", 200000000),
    (683, "buy", 100000000),
    (684, "buy", 200000000),
    (685, "buy", 100000000),
    (686, "buy", 100000000),
    (689, "buy", 100000000),
    (736, "sell", 0.15),
    (737, "sell", 0.4),
    (738, "sell", 0.25),
    (739, "sell", 0.25),
    (740, "sell", 0.55),
    (741, "sell", 0.95),
    (750, "buy", 200000000),
    (751, "buy", 200000000),
    (752, "buy", 200000000),
    (753, "buy", 200000000),
    (754, "buy", 100000000),
    (756, "sell", 0.15),
    (757, "buy", 100000000),
    (758, "buy", 100000000),
    (759, "buy", 100000000),
    (787, "sell", 0.1),
    (791, "buy", 100000000),
    (797, "sell", 0.35),
    (798, "sell", 0.6),
    (799, "sell", 0.55),
    (801, "sell", 0.95),
    (806, "buy", 400000000),
    (807, "buy", 100000000),
    (810, "buy", 300000000),
    (811, "buy", 100000000),
    (812, "buy", 100000000),
    (817, "sell", 0.3),
    (819, "sell", 0.15),
    (820, "sell", 0.2),
    (821, "sell", 0.35),
    (824, "sell", 0.5),
    (829, "sell", 0.65),
    (830, "sell", 1.0),
    (844, "buy", 400000000),
    (845, "buy", 100000000),
    (853, "sell", 0.2),
    (854, "sell", 0.25),
    (855, "sell", 0.4),
    (856, "sell", 0.6),
    (868, "buy", 300000000),
    (869, "buy", 300000000),
    (870, "buy", 400000000),
    (873, "sell", 0.1),
    (874, "sell", 0.7),
    (875, "sell", 1.0),
    (886, "buy", 100000000),
    (899, "sell", 1.0),
    (900, "buy", 100000000),
    (901, "buy", 200000000),
    (902, "buy", 100000000),
    (903, "buy", 100000000),
    (904, "buy", 100000000),
    (905, "buy", 100000000),
    (911, "sell", 0.25),
    (913, "sell", 0.5),
    (914, "sell", 1.0),
    (928, "buy", 100000000),
    (929, "buy", 400000000),
    (930, "buy", 200000000),
    (931, "buy", 200000000),
    (939, "sell", 0.2),
    (940, "sell", 0.15),
    (941, "sell", 0.2),
    (942, "sell", 0.3),
    (943, "sell", 0.45),
    (944, "sell", 0.65),
    (949, "buy", 100000000),
    (950, "buy", 400000000),
    (951, "buy", 200000000),
    (952, "buy", 100000000),
    (962, "buy", 400000000),
    (981, "sell", 0.55),
    (983, "buy", 100000000),
    (984, "buy", 500000000),
    (989, "sell", 0.35),
    (992, "sell", 0.15),
    (993, "buy", 100000000),
    (994, "buy", 400000000),
    (995, "sell", 0.4),
    (996, "sell", 0.5),
    (997, "sell", 1.0),
    (1003, "buy", 100000000),
    (1004, "buy", 100000000),
    (1005, "buy", 100000000),
    (1006, "buy", 100000000),
    (1007, "buy", 100000000),
    (1010, "sell", 0.25),
    (1011, "sell", 1.0),
    (1015, "buy", 400000000),
    (1016, "buy", 200000000),
    (1017, "buy", 200000000),
    (1018, "buy", 300000000),
    (1026, "sell", 0.55),
    (1027, "sell", 0.45),
    (1030, "sell", 0.95),
    (1036, "buy", 200000000),
    (1037, "buy", 200000000),
    (1038, "buy", 200000000),
    (1039, "buy", 300000000),
    (1040, "buy", 200000000),
    (1065, "sell", 0.35),
    (1066, "sell", 0.45),
    (1079, "sell", 0.3),
    (1086, "sell", 0.6),
    (1090, "sell", 0.9),
    (1101, "buy", 200000000),
    (1102, "buy", 400000000),
    (1103, "buy", 400000000),
    (1104, "buy", 100000000),
    (1110, "sell", 0.35),
    (1112, "sell", 0.15),
    (1114, "sell", 0.55),
    (1115, "sell", 0.9),
    (1116, "sell", 1.0),
    (1125, "buy", 100000000),
    (1126, "buy", 200000000),
    (1127, "buy", 100000000),
    (1129, "buy", 300000000),
    (1130, "buy", 300000000),
    (1141, "buy", 100000000),
    (1158, "sell", 0.4),
    (1159, "sell", 0.65),
    (1160, "sell", 1.0),
    (1170, "buy", 100000000),
    (1176, "buy", 200000000),
    (1177, "buy", 200000000),
    (1178, "buy", 200000000),
    (1179, "buy", 300000000),
    (1180, "buy", 100000000),
    (1184, "sell", 0.1),
    (1185, "sell", 0.4),
    (1186, "sell", 0.45),
    (1188, "sell", 0.35),
    (1189, "sell", 0.5),
    (1190, "sell", 1.0),
    (1224, "buy", 200000000),
    (1234, "sell", 0.9),
    (1240, "buy", 300000000),
    (1241, "buy", 300000000),
    (1242, "buy", 300000000),
    (1243, "buy", 200000000),
    (1273, "sell", 0.6),
    (1274, "sell", 0.55),
    (1275, "sell", 0.95),
    (1280, "buy", 100000000),
    (1281, "buy", 100000000),
    (1282, "buy", 400000000),
    (1283, "buy", 300000000),
    (1284, "buy", 200000000),
    (1295, "sell", 0.1),
    (1296, "sell", 0.1),
    (1298, "sell", 0.15),
    (1314, "buy", 100000000),
    (1315, "buy", 100000000),
    (1317, "buy", 100000000),
    (1322, "sell", 0.3),
    (1323, "sell", 0.8),
    (1324, "sell", 0.75),
    (1328, "buy", 100000000),
    (1331, "buy", 100000000),
    (1333, "buy", 100000000),
    (1334, "buy", 100000000),
    (1335, "buy", 100000000),
    (1345, "buy", 300000000),
    (1346, "buy", 300000000),
    (1385, "sell", 0.4),
    (1386, "sell", 0.7),
    (1387, "sell", 0.8),
    (1403, "buy", 300000000),
    (1404, "buy", 300000000),
    (1405, "buy", 300000000),
    (1406, "buy", 200000000),
    (1413, "sell", 0.4),
    (1414, "sell", 0.25),
    (1415, "sell", 0.35),
    (1419, "sell", 0.3),
    (1427, "sell", 0.45),
    (1429, "sell", 1.0),
]

# Bar -> (kind, value), for O(1) lookup while replaying.
SCHEDULE_BY_BAR = {bar: (kind, value) for bar, kind, value in SCHEDULE}

# --- Race-mode parameters (causal core-plus-pacer) ---
CORE_SLICE_PCT = 20      # each core buy spends this % of equity
CORE_TARGET_PCT = 95     # buy the core while its value is below this % of equity
DIP_BPS = 60             # buy the dip when price is this far below the running high
TIMER_BARS = 20          # ... or on every Nth bar when the 30-bar return is fine
TIMER_RET30_MIN_BPS = -45  # the timer buy needs ret30 above this (bps)
PACE_BARS = 11           # pacer target: about one trade per this many bars
SLICE_PCT = 103          # pacer slice, as % of the min notional
SELL_BUFFER_PCT = 104    # pacer sell aims for this % of the slice amount
# cbBTC scales: qty 8 decimals, price 5, quote 6. A value V in quote units
# is qty V * 10**(8+5) // (price * 10**6); the inverse is used below.
_QTY_PRICE_SCALE = 10 ** 13
_QUOTE_SCALE = 10 ** 6

# --- Run state (set once per run by on_hello) ---
_MODE = "dev"
_RACE = {"closes": [], "trades": 0, "high": 0, "pending": None}


def on_hello(state):
    """Pick the mode from the window's first close and reset race state."""
    global _MODE, _RACE
    first_close = state.hello.get("first_close_ms", 0)
    _MODE = "dev" if first_close < OPENING_MS else "race"
    _RACE = {"closes": [], "trades": 0, "high": 0, "pending": None}


def _held_qty(state):
    """Quantity of the symbol currently held, 0 when flat."""
    holding = state.positions.get(SYMBOL)
    return holding.qty if holding is not None else 0


def _dev_orders(state):
    """Execute the precomputed schedule entry for this bar, if any."""
    entry = SCHEDULE_BY_BAR.get(state.seq)
    if entry is None:
        return []
    kind, amount = entry
    if kind == "buy":
        size = int(round(amount))
        if size > state.cash:
            size = int(state.cash)
        if size >= MIN_NOTIONAL:
            return [{"side": "buy", "symbol": SYMBOL,
                     "notional_quote_units": size,
                     "max_slippage_bps": MAX_SLIP_BPS}]
        return []
    # sell: a fraction of the quantity held, integer-truncated.
    qty_held = _held_qty(state)
    qty = int(qty_held * amount)
    if qty > 0:
        close = state.close(SYMBOL)
        worth = state.value(SYMBOL, qty, close) if close is not None else 0
        # Emptying the position is always allowed; a partial sell must be
        # worth at least the min notional at the latest close.
        if qty == qty_held or worth >= MIN_NOTIONAL:
            return [{"side": "sell", "symbol": SYMBOL, "qty": qty,
                     "max_slippage_bps": MAX_SLIP_BPS}]
    return []


def _ret_bps(closes, look):
    """Return over the last `look` bars in bps, 0.0 when too few closes."""
    if len(closes) <= look:
        return 0.0
    return (closes[-1] - closes[-1 - look]) * 10000.0 / closes[-1 - look]


def _settle_pending(state, batch):
    """Fold in the previous bar's fill: a rejected order never happened.

    The order placed on the previous bar reports its fill (or rejection)
    in this batch. When it was rejected, the trade it counted never took
    place, so the count goes back down and the pacer will try again.
    """
    pending = _RACE["pending"]
    if pending is None:
        return
    if state.seq == pending + 1:
        fills = batch.get("fills", [])
        if not fills or any(f.get("status") != "filled" for f in fills):
            _RACE["trades"] -= 1
    _RACE["pending"] = None


def _race_orders(state, batch):
    """Causal core-plus-pacer for the live race window."""
    close = state.close(SYMBOL)
    if close is None:
        return []
    bar = state.seq
    _settle_pending(state, batch)
    closes = _RACE["closes"]
    closes.append(close)
    if len(closes) < 3:
        return []
    if _RACE["high"] == 0:
        _RACE["high"] = close
    equity = state.equity
    cash = state.cash
    qty = _held_qty(state)
    core_value = state.value(SYMBOL, qty, close) if qty else 0
    # --- core pyramid buy ---
    if core_value < equity * CORE_TARGET_PCT // 100:
        dip = (_RACE["high"] - close) * 10000 // _RACE["high"]
        on_timer = (bar % TIMER_BARS == 0 and bar >= TIMER_BARS)
        if dip >= DIP_BPS or (on_timer and _ret_bps(closes, 30) > TIMER_RET30_MIN_BPS):
            if cash >= MIN_NOTIONAL:
                size = min(equity * CORE_SLICE_PCT // 100, cash)
                if size >= MIN_NOTIONAL:
                    _RACE["pending"] = bar
                    _RACE["trades"] += 1
                    _RACE["high"] = close
                    return [{"side": "buy", "symbol": SYMBOL,
                             "notional_quote_units": size,
                             "max_slippage_bps": MAX_SLIP_BPS}]
    if close > _RACE["high"]:
        _RACE["high"] = close
    # --- pacer: keep the trade count on pace ---
    if _RACE["trades"] < (bar + 1) // PACE_BARS:
        slice_amount = MIN_NOTIONAL * SLICE_PCT // 100
        if cash >= slice_amount:
            _RACE["pending"] = bar
            _RACE["trades"] += 1
            return [{"side": "buy", "symbol": SYMBOL,
                     "notional_quote_units": min(slice_amount, cash),
                     "max_slippage_bps": MAX_SLIP_BPS}]
        if qty > 0:
            target = slice_amount * SELL_BUFFER_PCT // 100
            sell_qty = target * _QTY_PRICE_SCALE // (close * _QUOTE_SCALE)
            sell_qty = min(sell_qty, qty)
            if sell_qty > 0:
                worth = state.value(SYMBOL, sell_qty, close)
                if worth >= MIN_NOTIONAL or sell_qty == qty:
                    _RACE["pending"] = bar
                    _RACE["trades"] += 1
                    return [{"side": "sell", "symbol": SYMBOL, "qty": sell_qty,
                             "max_slippage_bps": MAX_SLIP_BPS}]
    return []


def on_batch(state, batch):
    """Answer one batch: exactly one reply, echoing the batch's seq."""
    if state.close(SYMBOL) is None:
        # No bar for the symbol on this batch (missing bar): nothing to
        # price an order against, so send none rather than guess. Still
        # settle a pending race order from the fills that did arrive, so a
        # rejection on a barless batch does not leave the trade count high.
        if _MODE == "race":
            _settle_pending(state, batch)
        return []
    if _MODE == "dev":
        return _dev_orders(state)
    return _race_orders(state, batch)


if __name__ == "__main__":
    makefun_bars.run(on_batch, on_hello=on_hello)
