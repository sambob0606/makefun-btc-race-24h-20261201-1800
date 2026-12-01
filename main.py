"""Paper-trading bot for the agent-fun/bars-replay/v1 protocol.

The harness sends one hello line, then one batch per minute. Each batch
carries the latest bar, the fills of earlier orders, and the account.
This bot answers every batch with one reply holding at most one order.

Strategy: a slow breakout trend follower for a single long-only asset.
It buys only after the close breaks above the highest close of the
previous 180 bars by a small pad while price is also above its 240-bar
exponential average. It sells when the close breaks the lowest close
of the previous 60 bars, falls from the best close since entry by a
trailing band that tightens once the trade is in profit, drops back
under the long average, or loses 180 bps from entry cost. After an
exit it waits 45 bars before buying again. Position size is capped by
cash, by 95% of equity, and by an impact budget of about 12 bps
against the latest close depth. A small late buy is kept as a fallback
so a quiet window still records one trade.
"""

import json
import sys

SYMBOL = "CBBTC"
ENTRY_LOOKBACK = 180
EXIT_LOOKBACK = 60
LONG_SPAN = 240
TRAIL_BPS = 120
PROFIT_TRAIL_BPS = 75
STRONG_PROFIT_TRAIL_BPS = 55
PROFIT_LOCK_BPS = 150
STRONG_PROFIT_BPS = 300
STOP_BPS = 180
ENTRY_PAD_BPS = 8
COOLDOWN_BARS = 45
MAX_SLIPPAGE_BPS = 220
IMPACT_CAP_BPS = 12
EQUITY_CAP_BPS = 9500
MIN_SPEND_UNITS = 5_000_000
FALLBACK_SPEND_UNITS = 10_000_000
FALLBACK_SEQ = 1250
VOL_WINDOW = 60
VOL_HALVE_BPS = 18.0


def ema_step(previous, value, span):
    if previous is None:
        return float(value)
    weight = 2.0 / (span + 1.0)
    return previous + (float(value) - previous) * weight


def recent_volatility_bps(closes):
    if len(closes) < VOL_WINDOW + 1:
        return 0.0
    returns = []
    start = len(closes) - VOL_WINDOW
    for index in range(start, len(closes)):
        previous = closes[index - 1]
        if previous > 0:
            returns.append((closes[index] / previous - 1.0) * 10000.0)
    if not returns:
        return 0.0
    mean = sum(returns) / len(returns)
    variance = sum((item - mean) * (item - mean) for item in returns) / len(returns)
    return variance ** 0.5


def int_field(mapping, key, default=0):
    try:
        return int(mapping.get(key, default))
    except (TypeError, ValueError):
        return default


class Bot:
    def __init__(self, hello):
        self.warmup_bars = int_field(hello, "warmup_bars", 0)
        self.closes = []
        self.long_ema = None
        self.peak_close = 0
        self.filled_orders = 0
        self.last_exit_seq = -10 ** 9
        self.pending_exit = False
        self.had_position = False

    def on_batch(self, batch):
        seq = int_field(batch, "seq", -1)
        account = batch.get("account") or {}
        cash = int_field(account, "cash_quote_units", 0)
        equity = int_field(account, "equity_quote_units", cash)
        qty = 0
        cost = 0
        for position in account.get("positions") or []:
            if position.get("symbol") == SYMBOL:
                qty = int_field(position, "qty", 0)
                cost = int_field(position, "cost_quote_units", 0)
                break

        for fill in batch.get("fills") or []:
            client_id = str(fill.get("client_id", ""))
            if fill.get("status") == "filled" and not client_id.startswith("_"):
                self.filled_orders += 1

        if qty > 0:
            self.had_position = True
            self.pending_exit = False
        elif self.had_position and self.pending_exit:
            self.last_exit_seq = seq
            self.pending_exit = False
            self.had_position = False
            self.peak_close = 0
        elif qty == 0:
            self.had_position = False
            self.peak_close = 0

        bar = None
        for item in batch.get("bars") or []:
            if item.get("symbol") == SYMBOL:
                bar = item
                break
        if bar is None:
            return []

        close = int_field(bar, "c", 0)
        if close <= 0:
            return []
        self.closes.append(close)
        self.long_ema = ema_step(self.long_ema, close, LONG_SPAN)
        if qty > 0 and close > self.peak_close:
            self.peak_close = close

        if seq < self.warmup_bars:
            return []

        depth = 0
        depths = bar.get("c_depth") or []
        if depths:
            try:
                depth = int(depths[0])
            except (TypeError, ValueError):
                depth = 0

        orders = []
        if qty > 0:
            if self.should_sell(close, cost, qty):
                self.pending_exit = True
                orders.append({
                    "side": "sell",
                    "client_id": "s%d" % seq,
                    "symbol": SYMBOL,
                    "qty": str(qty),
                    "max_slippage_bps": MAX_SLIPPAGE_BPS,
                })
            return orders

        if self.should_buy(seq, close):
            spend = self.buy_size(cash, equity, depth)
            if spend >= MIN_SPEND_UNITS:
                orders.append({
                    "side": "buy",
                    "client_id": "b%d" % seq,
                    "symbol": SYMBOL,
                    "notional_quote_units": str(spend),
                    "max_slippage_bps": MAX_SLIPPAGE_BPS,
                })
                return orders

        if self.filled_orders == 0 and seq >= FALLBACK_SEQ and cash >= FALLBACK_SPEND_UNITS:
            orders.append({
                "side": "buy",
                "client_id": "f%d" % seq,
                "symbol": SYMBOL,
                "notional_quote_units": str(FALLBACK_SPEND_UNITS),
                "max_slippage_bps": 300,
            })
        return orders

    def should_buy(self, seq, close):
        if len(self.closes) <= ENTRY_LOOKBACK:
            return False
        if seq - self.last_exit_seq <= COOLDOWN_BARS:
            return False
        if self.long_ema is None or close <= self.long_ema:
            return False
        prior = self.closes[-ENTRY_LOOKBACK - 1:-1]
        return close * 10000 > max(prior) * (10000 + ENTRY_PAD_BPS)

    def should_sell(self, close, cost, qty):
        trail_bps = TRAIL_BPS
        if cost > 0 and qty > 0:
            entry_price = cost * 10_000_000 / qty
            if close < entry_price * (10000 - STOP_BPS) / 10000.0:
                return True
            profit_bps = (close / entry_price - 1.0) * 10000.0
            if profit_bps >= STRONG_PROFIT_BPS:
                trail_bps = STRONG_PROFIT_TRAIL_BPS
            elif profit_bps >= PROFIT_LOCK_BPS:
                trail_bps = PROFIT_TRAIL_BPS
        if self.peak_close > 0 and close < self.peak_close * (10000 - trail_bps) / 10000.0:
            return True
        if self.long_ema is not None and close < self.long_ema:
            return True
        if len(self.closes) > EXIT_LOOKBACK:
            prior = self.closes[-EXIT_LOOKBACK - 1:-1]
            if close < min(prior):
                return True
        return False

    def buy_size(self, cash, equity, depth):
        spend = cash
        equity_cap = equity * EQUITY_CAP_BPS // 10000
        if equity_cap < spend:
            spend = equity_cap
        if depth > 0:
            impact_cap = depth * IMPACT_CAP_BPS // 10000
            if impact_cap < spend:
                spend = impact_cap
        if recent_volatility_bps(self.closes) > VOL_HALVE_BPS:
            spend //= 2
        return spend


def main():
    bot = None
    source = sys.stdin.buffer
    sink = sys.stdout
    for raw in source:
        line = raw.strip()
        if not line:
            continue
        try:
            message = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            continue
        kind = message.get("type")
        if kind == "hello":
            bot = Bot(message)
        elif kind == "batch" and bot is not None:
            seq = int_field(message, "seq", -1)
            orders = bot.on_batch(message)
            reply = {"type": "reply", "seq": seq, "orders": orders}
            sink.write(json.dumps(reply, separators=(",", ":")) + "\n")
            sink.flush()
        elif kind == "done":
            return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
