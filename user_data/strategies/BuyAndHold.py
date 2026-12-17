"""
BuyAndHold - BENCHMARK ONLY (not a real strategy).

It buys each coin once, on the first day of the backtest, and never sells.
The backtest closes the positions at the end of the period, so you get the
profit, drawdown and Sharpe of simply holding BTC and ETH, with the same data and fees
as MyStrategyV2. Compare the two result tables side by side.
"""

from pandas import DataFrame

from freqtrade.strategy import IStrategy


class BuyAndHold(IStrategy):
    INTERFACE_VERSION = 3

    timeframe = "1h"  # same timeframe as MyStrategyV2, so the numbers are comparable
    can_short = False
    startup_candle_count: int = 2

    # Switch off every automatic exit: the position is only closed at the end of the backtest.
    minimal_roi = {"0": 100}
    stoploss = -0.99
    trailing_stop = False
    use_exit_signal = False

    order_types = {
        "entry": "market",
        "exit": "market",
        "stoploss": "market",
        "stoploss_on_exchange": False,
    }

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return dataframe  # no indicators needed

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # "Buy" on every candle: Freqtrade only opens one position per coin
        # (limited by max_open_trades), so in practice it buys once on day 1.
        dataframe.loc[dataframe["volume"] > 0, "enter_long"] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["exit_long"] = 0
        return dataframe
