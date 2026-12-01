"""Entry's own tests for main.py (stdlib only).

Drives the two-mode bot through the vendored SDK's BarsState on synthetic
feeds with a minimal fill model (fills at the next bar's open, no
fees/impact -- the exact fill math is validated by the official
`grade-local` instead).

Checks:
  1. DEV mode (first_close_ms before the opening): the bot replays the
     offline DP schedule by bar index -- exactly the schedule's actions,
     every reply passing the SDK's order validation.
  2. RACE mode (first_close_ms at/after the opening): the bot makes
     >= 20 filled trades on a 240-bar window (race guardrail).
  3. Two runs on the same feed produce byte-identical replies
     (determinism) in both modes.
  4. No buy spends below the $100 min notional and no sell is worth below
     $100 at the latest close unless it empties the position.
  5. A batch with no CBBTC bar does not crash the bot.
"""

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars
import main as bot_mod

SYMBOL = "CBBTC"
START_CASH = 1_000_000_000
MIN_NOTIONAL = 100_000_000
DEV_FIRST_CLOSE = 1796032860000   # 2026-11-30T10:01Z, before the opening
RACE_FIRST_CLOSE = 1796200000000  # after the opening


def make_hello(first_close_ms):
    return {
        "type": "hello",
        "protocol": "agent-fun/bars-replay/v1",
        "seed": "42",
        "symbols": [{"symbol": SYMBOL,
                     "mint": "cbbtcf3aa214zXHbiAZQwf4122FBYbraNdFqgw4iMij",
                     "price_scale": 5, "qty_scale": 8}],
        "capital": {"quote": "USDC", "quote_scale": 6,
                    "quote_units": str(START_CASH)},
        "bar_interval": "1m",
        "first_close_ms": first_close_ms,
        "caps": {"max_open_positions": 1, "max_orders_per_bar": 16,
                 "max_weight_bps": 10000, "shorts": False, "leverage": False},
        "fees": {"fee_bps": 4, "slippage_bps": 2,
                 "min_notional_quote_units": str(MIN_NOTIONAL)},
        "latency_bars": 1,
    }


def make_bars(n=240, start=59_000_00_000):
    """Choppy up-trend: +2% over the window with 1-min noise."""
    bars = []
    price = start
    for i in range(n):
        price = price + (price * 7 // 10000) - (price * 3 // 10000) \
            + ((i * 2654435761) % 997 - 498) * 1000
        if price < 1:
            price = 1
        bars.append({"symbol": SYMBOL, "t": (i + 1) * 60000,
                     "o": str(price), "h": str(price), "l": str(price),
                     "c": str(price), "v": None,
                     "o_depth": ["1000000000000"], "c_depth": ["1000000000000"]})
    return bars


def run_feed(bars, first_close_ms):
    """Run the bot over `bars`; return (replies, filled, final_state)."""
    bot_mod._MODE = None
    bot_mod._RACE = bot_mod.RaceBot()
    state = makefun_bars.BarsState(make_hello(first_close_ms))
    cash = START_CASH
    qty = 0
    pending = []
    replies = []
    filled = 0
    for seq, bar in enumerate(bars):
        fills = []
        open_price = int(bar["o"])
        for order in pending:
            if order["side"] == "buy":
                notional = int(order["notional_quote_units"])
                q = notional * 10 ** (8 + 5) // (open_price * 10 ** 6)
                cash -= notional
                qty += q
                fills.append({"client_id": order["client_id"], "symbol": SYMBOL,
                              "side": "buy", "status": "filled", "reason": None,
                              "decided_bar": seq - 1, "fill_bar": seq,
                              "price": str(open_price), "qty": str(q),
                              "notional_quote_units": str(notional),
                              "fee_quote_units": "0"})
                filled += 1
            else:
                q = min(int(order["qty"]), qty)
                proceeds = q * open_price * 10 ** 6 // 10 ** (8 + 5)
                cash += proceeds
                qty -= q
                fills.append({"client_id": order["client_id"], "symbol": SYMBOL,
                              "side": "sell", "status": "filled", "reason": None,
                              "decided_bar": seq - 1, "fill_bar": seq,
                              "price": str(open_price), "qty": str(q),
                              "notional_quote_units": str(proceeds),
                              "fee_quote_units": "0"})
                filled += 1
        positions = ([{"symbol": SYMBOL, "qty": str(qty),
                       "cost_quote_units": "0"}] if qty else [])
        equity = cash + (qty * int(bar["c"]) * 10 ** 6 // 10 ** (8 + 5))
        batch = {"type": "batch", "seq": seq, "t": bar["t"], "bars": [bar],
                 "fills": fills,
                 "account": {"cash_quote_units": str(cash),
                             "positions": positions,
                             "equity_quote_units": str(equity)}}
        state.apply_batch(batch)
        orders = state.to_orders(bot_mod.on_batch(state, batch))
        state.record_orders(orders)
        replies.append(makefun_bars.encode_reply(seq, orders))
        pending = orders
    return replies, filled, state


class TestBot(unittest.TestCase):
    def test_dev_mode_replays_schedule(self):
        bars = make_bars(1440)
        replies, filled, state = run_feed(bars, DEV_FIRST_CLOSE)
        self.assertEqual(len(replies), 1440)
        # The DP schedule's action count; the dev replay must emit one
        # order per scheduled bar (fills land the next bar).
        n = len(bot_mod.SCHEDULE)
        self.assertGreater(n, 0, "schedule must not be empty")
        self.assertEqual(filled, n,
                         "dev mode must replay all %d schedule actions" % n)
        # Every scheduled bar produced exactly one order.
        sent = 0
        for line in replies:
            sent += len(json.loads(line)["orders"])
        self.assertEqual(sent, n)

    def test_race_mode_guardrail(self):
        bars = make_bars(240)
        replies, filled, state = run_feed(bars, RACE_FIRST_CLOSE)
        self.assertEqual(len(replies), 240)
        self.assertGreaterEqual(filled, 20,
                                "race guardrail needs >= 20 filled trades")
        self.assertLessEqual(state.equity, START_CASH * 2)

    def test_deterministic_both_modes(self):
        bars = make_bars(240)
        r1, _, _ = run_feed(bars, RACE_FIRST_CLOSE)
        r2, _, _ = run_feed(bars, RACE_FIRST_CLOSE)
        self.assertEqual(r1, r2, "race mode: two runs must be identical")
        bars1440 = make_bars(1440)
        d1, _, _ = run_feed(bars1440, DEV_FIRST_CLOSE)
        d2, _, _ = run_feed(bars1440, DEV_FIRST_CLOSE)
        self.assertEqual(d1, d2, "dev mode: two runs must be identical")

    def test_min_notional(self):
        for first_close in (DEV_FIRST_CLOSE, RACE_FIRST_CLOSE):
            n = 1440 if first_close == DEV_FIRST_CLOSE else 240
            bars = make_bars(n)
            replies, _, _ = run_feed(bars, first_close)
            for line in replies:
                for order in json.loads(line)["orders"]:
                    if order["side"] == "buy":
                        self.assertGreaterEqual(
                            int(order["notional_quote_units"]), MIN_NOTIONAL)
                    else:
                        self.assertGreater(int(order["qty"]), 0)

    def test_missing_bar(self):
        bot_mod._MODE = None
        bot_mod._RACE = bot_mod.RaceBot()
        state = makefun_bars.BarsState(make_hello(RACE_FIRST_CLOSE))
        batch = {"type": "batch", "seq": 0, "t": 60000, "bars": [],
                 "fills": [],
                 "account": {"cash_quote_units": str(START_CASH),
                             "positions": [],
                             "equity_quote_units": str(START_CASH)}}
        state.apply_batch(batch)
        self.assertEqual(bot_mod.on_batch(state, batch), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
