"""
MyStrategyV2 - signal-based spot strategy for BTC/EUR and ETH/EUR (long only).

REFERENCE SETTINGS (December 2026)
   For paper trading (dry-run) over a fixed test period, set USE_KILL_SWITCH = False in section 3.
   EMA 5/20 on daily candles, hysteresis band 0.5% ON, take profit OFF, kill switch ON at -50% of
   START_CAPITAL (1000 EUR in dry-run; 100 for the live test, with TRANCHE 10, SELL_CHUNK 20,
   MAX_INVESTED 40, DUST 5), slices 100 / 200 EUR, cap 500 EUR per coin, market orders.
Base rules below, plus THREE FEATURES added in version 2 (each can be switched on/off in section 3).

PLAIN-LANGUAGE RULES (each coin is traded independently, every day of the week)

 09:00 Paris time (08:00 UTC)
   trend clearly DOWN (fast EMA below slow EMA by more than the band) -> SELL 200 EUR worth (or what is left)
   trend clearly UP   (fast EMA above slow EMA by more than the band)
                      AND vol is high                                 -> BUY 100 EUR
   trend in the "grey zone" (within the band)                         -> nothing (hold)

 22:00 Paris time (21:00 UTC)
   trend clearly UP AND a position is open AND the position is in profit
   AND price now > price at the morning observation                   -> BUY 100 EUR
   otherwise                                                           -> nothing (never sells in the evening)

 Limits: never more than 500 EUR invested (at cost) per coin, no short selling.

THE THREE NEW FEATURES
 1. HYSTERESIS BAND (USE_HYSTERESIS / HYST_BAND): the slow and fast EMA must differ by more than
    HYST_BAND (0.5%) before the strategy buys or sells. Between the two limits it does nothing.
    Goal: avoid the flip-flop trades (and fees) when the two averages hover around each other.
 2. TAKE PROFIT (USE_TAKE_PROFIT / TAKE_PROFIT): when the position in one coin is up +20% versus
    its average purchase price, the WHOLE position in that coin is sold (checked all day long).
    SWITCHED OFF in the final version: in backtests it cut the big winners (+20%: about 28 points of
    return lost; +35% / +50%: 10 / 4 points lost for a slightly smaller drawdown). The code is kept.
 3. KILL SWITCH (USE_KILL_SWITCH / KILL_DRAWDOWN): if the strategy's total value falls 50% below
    the STARTING CAPITAL (START_CAPITAL = the money you put in at the beginning), EVERY position
    in EVERY coin is sold (not only the coin that is losing) and the strategy stops trading for
    good. In dry-run/live a small file remembers this, so a restart does not bring it back to
    life: delete user_data/kill_switch_state.json to re-arm it.
    (Set KILL_FROM_PEAK = True to measure the fall from the highest value reached instead.)

DEFINITIONS
 - EMAs are computed on DAILY candles (UTC days) and only the LAST COMPLETED day is used,
   so there is no look-ahead.
 - "Vol" = daily realized volatility = sqrt(sum of the 24 squared hourly log-returns of the UTC day).
   "High" = yesterday's value is above the average of the 20 days BEFORE yesterday.
 - Times are fixed in UTC: 08:00 and 21:00 UTC = 09:00 / 22:00 Paris in winter,
   10:00 / 23:00 Paris in summer (avoids daylight-saving complications).

HOW TO READ THIS FILE
 - Lines starting with "#" are comments: the computer ignores them, they are there for you.
 - The settings in CAPITAL LETTERS (section 3) are the "dials" you can turn to test variants.
 - Everything else: change only if you know why.
"""

# ======================================================================================
# SECTION 1 - IMPORTS (borrowed toolboxes)
# ======================================================================================
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from pandas import DataFrame

from freqtrade.enums import RunMode
from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy, merge_informative_pair


logger = logging.getLogger(__name__)


# ======================================================================================
# SECTION 2 - THE STRATEGY CLASS
# ======================================================================================
class MyStrategyV2(IStrategy):
    INTERFACE_VERSION = 3

    # ----------------------------------------------------------------------------------
    # SECTION 3 - YOUR DIALS
    # ----------------------------------------------------------------------------------
    EMA_FAST = 5  # days: the "quick" average of prices (reacts fast)
    EMA_SLOW = 20  # days: the "slow" average (reacts slowly)
    VOL_WINDOW = 20  # days used to compute the "normal" volatility level

    # Money sizes, in EUR.
    #   BACKTEST / DRY-RUN with 1000 EUR wallet (current values):
    TRANCHE = 100.0  # EUR bought per buy
    SELL_CHUNK = 200.0  # EUR sold per sell event
    MAX_INVESTED = 500.0  # EUR at cost, per coin
    DUST = 20.0  # if less than this would remain after a sale, sell everything instead
    START_CAPITAL = 1000.0  # EUR you start with: the kill switch measures its -50% from this number
    #   SMALL LIVE TEST with 100 EUR (replace the 5 lines above by these values):
    #       TRANCHE = 10.0 | SELL_CHUNK = 20.0 | MAX_INVESTED = 40.0 | DUST = 5.0 | START_CAPITAL = 100.0
    #   Kraken has a minimum order size per coin: if TRANCHE is below it, the bot skips the buy.

    MORNING_UTC = 8  # decision time 1: 08:00 UTC = 09:00 Paris in winter
    EVENING_UTC = 21  # decision time 2: 21:00 UTC = 22:00 Paris in winter

    # On/off switches for the original variants
    USE_VOL_FILTER = True  # False = ignore volatility completely
    INVERT_VOL = False  # True = buy when volatility is NOT high
    USE_EVENING_ADD = True  # False = no evening buy

    # NEW 1 - hysteresis band
    USE_HYSTERESIS = True  # False = old behaviour (any gap between the two EMAs counts)
    HYST_BAND = 0.005  # 0.005 = the fast EMA must be 0.5% above/below the slow EMA to act

    # NEW 2 - take profit
    USE_TAKE_PROFIT = False  # False = never sell just because the profit is big
    TAKE_PROFIT = 0.20  # 0.20 = sell the whole coin position at +20% (vs average purchase price)

    # NEW 3 - kill switch
    USE_KILL_SWITCH = True  # False = no emergency stop
    KILL_DRAWDOWN = 0.50  # 0.50 = emergency stop when the value has fallen 50%
    KILL_FROM_PEAK = False  # False: fall measured from START_CAPITAL (loss since the very beginning)
    #                         True: fall measured from the highest value reached (max drawdown)

    # ----------------------------------------------------------------------------------
    # SECTION 4 - FREQTRADE SETTINGS
    # ----------------------------------------------------------------------------------
    timeframe = "1h"
    can_short = False

    # Warm-up (hourly candles loaded before the first decision). Kraken serves ~720 hourly candles.
    startup_candle_count: int = 24 * 23

    # Freqtrade's own automatic exits are switched off: exits come from our rules (section 9).
    minimal_roi = {"0": 100}  # +10000% = never reached = disabled
    stoploss = -0.99  # -99% = practically disabled (the kill switch is our emergency stop)
    trailing_stop = False
    use_exit_signal = False
    exit_profit_only = False
    ignore_roi_if_entry_signal = False

    position_adjustment_enable = True
    max_entry_position_adjustment = -1

    order_types = {
        "entry": "market",
        "exit": "market",
        "stoploss": "market",
        "stoploss_on_exchange": False,
    }
    order_time_in_force = {"entry": "GTC", "exit": "GTC"}

    # ----------------------------------------------------------------------------------
    # The strategy's memory (kept while the bot runs)
    # ----------------------------------------------------------------------------------
    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self._killed = False  # True once the kill switch has fired
        self._peak_equity = float(self.START_CAPITAL)  # highest strategy value seen so far
        self._saved_peak = float(self.START_CAPITAL)  # last peak written to the state file

    # In dry-run / live only, the kill switch state is stored in a small file so that
    # a restart of the bot does not forget it. Backtests never touch that file.
    def _state_file(self) -> Path | None:
        if self.config.get("runmode") in (RunMode.LIVE, RunMode.DRY_RUN):
            return Path(self.config["user_data_dir"]) / "kill_switch_state.json"
        return None

    def _save_state(self) -> None:
        path = self._state_file()
        if path is None:
            return
        try:
            path.write_text(
                json.dumps(
                    {
                        "killed": self._killed,
                        "peak": self._peak_equity,
                        "time": datetime.now(timezone.utc).isoformat(),
                    }
                )
            )
            self._saved_peak = self._peak_equity
        except Exception as exc:  # never crash the bot because of a file problem
            logger.warning(f"Could not write {path}: {exc}")

    # Called once when the bot starts: reload the kill switch memory if there is one.
    def bot_start(self, **kwargs) -> None:
        path = self._state_file()
        if path is None or not path.exists():
            return
        try:
            state = json.loads(path.read_text())
            self._killed = bool(state.get("killed", False))
            self._peak_equity = float(state.get("peak", self.START_CAPITAL))
            self._saved_peak = self._peak_equity
            if self._killed:
                logger.warning(f"KILL SWITCH is ACTIVE (read from {path}): no new trades. Delete the file to re-arm.")
        except Exception as exc:
            logger.warning(f"Could not read {path}: {exc}")

    # ======================================================================================
    # SECTION 5 - EXTRA DATA: DAILY CANDLES
    # ======================================================================================
    def informative_pairs(self):
        return [(pair, "1d") for pair in self.dp.current_whitelist()]

    # ======================================================================================
    # SECTION 6 - INDICATORS (the calculation step: one spreadsheet row per hour)
    # ======================================================================================
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        df = dataframe

        # ---- 6a. TREND: EMAs on DAILY candles ----
        inf = self.dp.get_pair_dataframe(pair=metadata["pair"], timeframe="1d")
        inf["ema_fast"] = inf["close"].ewm(span=self.EMA_FAST, adjust=False, min_periods=self.EMA_FAST).mean()
        inf["ema_slow"] = inf["close"].ewm(span=self.EMA_SLOW, adjust=False, min_periods=self.EMA_SLOW).mean()
        # merge_informative_pair attaches the daily values to the hourly rows, shifted so that a day
        # only becomes visible once it has CLOSED (no look-ahead). Columns: ema_fast_1d, ema_slow_1d.
        df = merge_informative_pair(df, inf[["date", "ema_fast", "ema_slow"]], self.timeframe, "1d", ffill=True)

        # NEW (hysteresis): trend_state has THREE values instead of two:
        #   +1 = clearly UP    (fast EMA above slow EMA * (1 + band))
        #   -1 = clearly DOWN  (fast EMA below slow EMA * (1 - band))
        #    0 = grey zone     (in between: do nothing)
        #  NaN = not enough history yet
        band = self.HYST_BAND if self.USE_HYSTERESIS else 0.0
        fast = df["ema_fast_1d"]
        slow = df["ema_slow_1d"]
        known = fast.notna() & slow.notna()
        state = np.where(fast > slow * (1.0 + band), 1.0, np.where(fast < slow * (1.0 - band), -1.0, 0.0))
        df["trend_state"] = np.where(known, state, np.nan)

        if df["trend_state"].isna().all():
            logger.warning(
                f"{metadata['pair']}: daily trend not available (not enough daily history for "
                f"EMA {self.EMA_SLOW}). No trades will be made. Download more daily data or start the backtest later."
            )

        # ---- 6b. VOLATILITY: how much the price "jitters" during a day ----
        df["logret"] = np.log(df["close"] / df["close"].shift(1))
        df["r2"] = df["logret"] ** 2
        df["day"] = df["date"].dt.floor("D")
        daily = df.groupby("day").agg(r2=("r2", "sum"), n=("close", "count"))
        daily = daily.asfreq("D")
        daily.loc[daily["n"] != 24, "r2"] = np.nan  # a day with missing hours is unreliable
        daily["rv"] = np.sqrt(daily["r2"])
        rv_ref = daily["rv"].shift(1).rolling(self.VOL_WINDOW).mean()
        vol_high = pd.Series(
            np.where(daily["rv"].notna() & rv_ref.notna(), (daily["rv"] > rv_ref).astype(float), np.nan),
            index=daily.index,
        )
        signals = pd.DataFrame({"vol_high": vol_high, "rv_d": daily["rv"], "rv_ref_d": rv_ref}, index=daily.index).shift(1)
        for col in signals.columns:
            df[col] = df["day"].map(signals[col])

        # ---- 6c. HOUR and "price up since this morning?" ----
        df["hour"] = df["date"].dt.hour
        df["day_up"] = (df["close"] > df["close"].shift(13)).astype(int)
        return df

    def _vol_ok(self, vol_high) -> bool:
        if not self.USE_VOL_FILTER:
            return True
        if vol_high is None or pd.isna(vol_high):
            return False
        return (vol_high == 0) if self.INVERT_VOL else (vol_high == 1)

    # ======================================================================================
    # SECTION 7 - FIRST BUY (from "no position" to "long")
    # ======================================================================================
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        signal_hour = (self.MORNING_UTC - 1) % 24
        vol_cond = dataframe["vol_high"].apply(self._vol_ok)
        # trend_state == 1 means "clearly up" (outside the hysteresis band)
        mask = (dataframe["hour"] == signal_hour) & (dataframe["trend_state"] == 1) & vol_cond & (dataframe["volume"] > 0)
        dataframe.loc[mask, ["enter_long", "enter_tag"]] = (1, "morning_signal")
        return dataframe

    # Size of the FIRST buy of a position.
    def custom_stake_amount(
        self,
        pair: str,
        current_time: datetime,
        current_rate: float,
        proposed_stake: float,
        min_stake: float | None,
        max_stake: float,
        leverage: float,
        entry_tag: str | None,
        side: str,
        **kwargs,
    ) -> float:
        stake = self.TRANCHE
        if max_stake is not None and stake > max_stake:
            stake = max_stake
        if min_stake is not None and stake < min_stake:
            logger.warning(f"{pair}: TRANCHE {self.TRANCHE} EUR is below the exchange minimum ({min_stake} EUR): entry will be skipped.")
        logger.info(f"{pair}: first buy of {stake} EUR (morning signal).")
        return stake

    # NEW: last gate before ANY new position is opened. Once the kill switch has fired, say no.
    def confirm_trade_entry(
        self,
        pair: str,
        order_type: str,
        amount: float,
        rate: float,
        time_in_force: str,
        current_time: datetime,
        entry_tag: str | None,
        side: str,
        **kwargs,
    ) -> bool:
        if self.USE_KILL_SWITCH and self._killed:
            logger.warning(f"{pair}: new entry BLOCKED, the kill switch is active.")
            return False
        return True

    # ======================================================================================
    # SECTION 8 - STANDARD EXIT (deliberately empty)
    # ======================================================================================
    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["exit_long"] = 0
        return dataframe

    # ======================================================================================
    # SECTION 9 - THE HEART OF THE STRATEGY: EXTRA BUYS, PARTIAL SELLS, FINAL SELL
    # Freqtrade calls this function again and again for EVERY open position. We return:
    #     a positive number  -> BUY that many EUR more
    #     a negative number  -> SELL part (or all) of the position
    #     None               -> do nothing
    # The checks run in this order: (A) kill switch, (B) take profit, (C) the normal daily rules.
    # ======================================================================================
    def adjust_trade_position(
        self,
        trade: Trade,
        current_time,
        current_rate: float,
        current_profit: float,
        min_stake: float | None,
        max_stake: float,
        current_entry_rate: float,
        current_exit_rate: float,
        current_entry_profit: float,
        current_exit_profit: float,
        **kwargs,
    ) -> float | None:
        # ---- (A) KILL SWITCH: checked at every call, whatever the time ----
        if self._kill_switch_triggered(trade, current_rate):
            logger.warning(f"{trade.pair}: KILL SWITCH -> SELL EVERYTHING (every open position gets this order).")
            return -trade.stake_amount

        # ---- (B) TAKE PROFIT: checked at every call, whatever the time ----
        if self.USE_TAKE_PROFIT and current_exit_profit is not None and current_exit_profit >= self.TAKE_PROFIT:
            logger.info(f"{trade.pair}: TAKE PROFIT, position is up {current_exit_profit:.1%} -> SELL EVERYTHING.")
            return -trade.stake_amount

        # ---- (C) NORMAL DAILY RULES ----
        # Step 1: only act at the two decision hours (08:00 and 21:00 UTC).
        hour = current_time.hour
        if hour not in (self.MORNING_UTC, self.EVENING_UTC):
            return None

        # Step 2: act only ONCE per observation (skip if this position traded within the last hour).
        last_fill = trade.date_last_filled_utc
        if last_fill is not None and (current_time - last_fill).total_seconds() < 3600:
            return None

        # Step 3: read the latest row of the table prepared in section 6, check it is fresh.
        df, _ = self.dp.get_analyzed_dataframe(trade.pair, self.timeframe)
        if df is None or len(df) == 0:
            return None
        last = df.iloc[-1]
        expected_candle_hour = (hour - 1) % 24
        if int(last["hour"]) != expected_candle_hour:
            return None

        trend = last["trend_state"]  # +1 clearly up, -1 clearly down, 0 grey zone
        if pd.isna(trend):
            return None

        invested = trade.stake_amount

        # ---- MORNING (08:00 UTC) ----
        if hour == self.MORNING_UTC:
            if trend == -1:
                return self._sell(trade, current_exit_rate)
            if trend == 1 and self._vol_ok(last["vol_high"]):
                return self._buy(trade.pair, invested, max_stake, min_stake, "morning: trend up + vol high")
            return None  # grey zone, or no volatility signal: hold

        # ---- EVENING (21:00 UTC): buying only, never selling ----
        if hour == self.EVENING_UTC and self.USE_EVENING_ADD:
            if trend == 1 and current_profit > 0 and last["day_up"] == 1:
                return self._buy(trade.pair, invested, max_stake, min_stake, "evening add: in profit + price above morning")
        return None

    # ----------------------------------------------------------------------------------
    # HELPER _equity: total value of the strategy in EUR = starting capital
    #                 + profits already banked + profits/losses still on paper.
    # ----------------------------------------------------------------------------------
    def _equity(self, trade: Trade, current_rate: float) -> float:
        open_trades = Trade.get_trades_proxy(is_open=True)
        banked = Trade.get_total_closed_profit() + sum((t.realized_profit or 0.0) for t in open_trades)
        on_paper = 0.0
        for t in open_trades:
            if t.pair == trade.pair:
                price = current_rate
            else:
                df, _ = self.dp.get_analyzed_dataframe(t.pair, self.timeframe)
                price = float(df.iloc[-1]["close"]) if df is not None and len(df) else t.open_rate
            on_paper += t.amount * price - t.stake_amount
        return float(self.START_CAPITAL) + banked + on_paper

    # ----------------------------------------------------------------------------------
    # HELPER _kill_switch_triggered: True if the emergency stop is (or has just become) active.
    # ----------------------------------------------------------------------------------
    def _kill_switch_triggered(self, trade: Trade, current_rate: float) -> bool:
        if not self.USE_KILL_SWITCH:
            return False
        if self._killed:
            return True
        equity = self._equity(trade, current_rate)
        if equity > self._peak_equity:
            self._peak_equity = equity
            if self._peak_equity > self._saved_peak * 1.005:  # write the file only for meaningful new highs
                self._save_state()
        reference = self._peak_equity if self.KILL_FROM_PEAK else float(self.START_CAPITAL)
        drawdown = 1.0 - equity / reference
        if drawdown >= self.KILL_DRAWDOWN:
            self._killed = True
            logger.warning(
                f"KILL SWITCH FIRED: value {equity:.2f} EUR is {drawdown:.1%} below its reference "
                f"({reference:.2f} EUR). Selling ALL positions in ALL coins and stopping the strategy."
            )
            self._save_state()
            return True
        return False

    # ----------------------------------------------------------------------------------
    # HELPER _buy: buy one tranche, but only if every limit allows it.
    # ----------------------------------------------------------------------------------
    def _buy(self, pair: str, invested: float, max_stake: float, min_stake: float | None, reason: str) -> float | None:
        if invested + self.TRANCHE > self.MAX_INVESTED + 1e-6:
            logger.debug(f"{pair}: buy skipped, {self.MAX_INVESTED} EUR cap reached.")
            return None
        if max_stake is not None and max_stake < self.TRANCHE:
            logger.debug(f"{pair}: buy skipped, not enough free money in the wallet.")
            return None
        if min_stake is not None and min_stake > self.TRANCHE:
            logger.warning(f"{pair}: buy skipped, TRANCHE {self.TRANCHE} EUR is below the exchange minimum ({min_stake} EUR).")
            return None
        logger.info(f"{pair}: BUY {self.TRANCHE} EUR ({reason}); invested so far {invested:.2f} EUR.")
        return self.TRANCHE

    # ----------------------------------------------------------------------------------
    # HELPER _sell: sell SELL_CHUNK EUR worth, or everything if little would remain.
    # ----------------------------------------------------------------------------------
    def _sell(self, trade: Trade, exit_rate: float) -> float | None:
        value_now = trade.amount * exit_rate
        if value_now <= 0:
            return None
        if value_now - self.SELL_CHUNK < self.DUST:
            logger.info(f"{trade.pair}: SELL EVERYTHING (~{value_now:.2f} EUR), trend down.")
            return -trade.stake_amount
        units = self.SELL_CHUNK / exit_rate
        logger.info(f"{trade.pair}: SELL {self.SELL_CHUNK} EUR worth (~{units:.6f} coins), trend down.")
        return -(units * trade.stake_amount / trade.amount)
