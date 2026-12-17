# crypto-trd-bot

A simple, rule-based trading bot for BTC/EUR and ETH/EUR (spot, long only), built with
[Freqtrade](https://www.freqtrade.io) and written with the help of AI.

> **Not investment advice.** This is a personal learning project. Past backtest results do not
> predict future returns, and you can lose all the money you put in.

**Status:** paper trading (dry-run) on Kraken since 6 December 2026, planned for 3 months.

## The strategy (MyStrategyV2)

Each coin is traded independently.

| When (UTC) | Condition | Action |
|---|---|---|
| 08:00 | Trend clearly down | Sell 200 EUR (or what is left) |
| 08:00 | Trend clearly up and volatility high | Buy 100 EUR |
| 21:00 | Trend up, position in profit, price above the morning level | Add 100 EUR |
| otherwise | | Hold |

- **Trend:** 5-day EMA against 20-day EMA, last completed day. "Clearly" means a gap above 0.5%.
- **Volatility high:** yesterday's realised volatility (hourly returns) above its previous 20-day average.
- **Limits:** 500 EUR maximum per coin, market orders.
- **Kill switch:** sells everything and stops if the value falls 50% below the starting capital.
- **Take profit:** coded but switched off.

## Backtest results

1,000 EUR starting wallet, 0.8% fee per order, Binance price data.

| Period | | Return | Max drawdown | Sharpe |
|---|---|---|---|---|
| Jul 2023 - Aug 2026 | Strategy | +90.2% | 23.3% | 1.03 |
| | Buy and hold | +76.1% | 57.2% | 0.61 |
| Jul 2020 - Jun 2023 | Strategy | +250% | 23.2% | 1.54 |
| | Buy and hold | +482% | 77.2% | 1.17 |
| Sep - Nov 2026 (held back) | Strategy | +2.3% | | |
| | Market | -24% | | |

Read these with caution:

- The 0.5% band was picked as the best of three values on 2023-2026, so that period is flattering.
- In 2020-2023 the strategy earned about half of what buy and hold earned.
- The held-back period contains only two trades.
- No slippage or tax is modelled, and backtests use Binance data while the bot trades on Kraken.

## Run it

You need [Docker Desktop](https://www.docker.com/products/docker-desktop/).

1. Copy `user_data/config.example.json` to `user_data/config.json` and replace every `CHANGE_ME`.
   **Never upload `config.json`.**
2. Download price history:

       docker compose run --rm freqtrade download-data --config user_data/config.json --config user_data/config_download.json --pairs BTC/EUR ETH/EUR --timeframes 1h 1d --timerange 20200501-

3. Backtest:

       docker compose run --rm freqtrade backtesting --config user_data/config.json --config user_data/config_download.json --pairs BTC/EUR ETH/EUR --strategy MyStrategyV2 --timerange 20230701-20260831 --fee 0.008

   For buy and hold, use `--strategy BuyAndHold --stake-amount 490`.

4. Start paper trading (first set `USE_KILL_SWITCH` as you wish in the strategy file):

       docker compose up -d

## Files

| File | What it does |
|---|---|
| `user_data/strategies/MyStrategyV2.py` | The strategy, commented line by line |
| `user_data/strategies/BuyAndHold.py` | Benchmark for comparison |
| `user_data/signal_check.py` | Shows what the strategy saw each morning (read-only) |
| `user_data/config.example.json` | Settings template, without any password or key |
| `docker-compose.yml` | Starts the bot |
