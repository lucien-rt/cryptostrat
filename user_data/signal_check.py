#!/usr/bin/env python3
"""
signal_check.py - "What did MyStrategyV2 SEE each morning, and why did it (not) buy?"

It reads public Kraken candles (no API key, read-only, it cannot trade) and recomputes,
for each of the last days, the exact checks the strategy makes at 08:00 UTC:

   1. TREND : fast EMA(5) vs slow EMA(20) on DAILY closes, last COMPLETED day,
              with the 0.5% band  -> UP (+1), grey zone (0), DOWN (-1)
   2. VOL   : yesterday's realized volatility (24 hourly returns) versus the average
              of the 20 days before it -> high / not high

A first buy needs: TREND = UP  and  VOL = high.   (Same numbers as the strategy.)

Run it inside the Freqtrade container (it already has pandas and ccxt), for example:
   docker compose run --rm --entrypoint python freqtrade user_data/signal_check.py
"""

import sys

import numpy as np
import pandas as pd

# ---- same dials as MyStrategyV2 (change only if you changed the strategy) ----
EMA_FAST = 5
EMA_SLOW = 20
VOL_WINDOW = 20
HYST_BAND = 0.005
DAYS_TO_SHOW = 8


def analyse(hourly: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """hourly / daily: columns date (UTC), close. Returns one row per decision day."""
    # ---- trend, computed on daily closes ----
    d = daily.copy()
    d["day"] = d["date"].dt.floor("D")
    d = d.drop_duplicates("day").set_index("day").asfreq("D")
    fast = d["close"].ewm(span=EMA_FAST, adjust=False, min_periods=EMA_FAST).mean()
    slow = d["close"].ewm(span=EMA_SLOW, adjust=False, min_periods=EMA_SLOW).mean()
    state = pd.Series(
        np.where(fast > slow * (1 + HYST_BAND), 1.0, np.where(fast < slow * (1 - HYST_BAND), -1.0, 0.0)),
        index=d.index,
    ).where(fast.notna() & slow.notna())

    # ---- volatility, computed from hourly candles ----
    h = hourly.copy()
    h["logret"] = np.log(h["close"] / h["close"].shift(1))
    h["r2"] = h["logret"] ** 2
    h["day"] = h["date"].dt.floor("D")
    v = h.groupby("day").agg(r2=("r2", "sum"), n=("close", "count")).asfreq("D")
    v.loc[v["n"] != 24, "r2"] = np.nan  # incomplete day -> unknown (the strategy does the same)
    rv = np.sqrt(v["r2"])
    rv_ref = rv.shift(1).rolling(VOL_WINDOW).mean()
    vol_high = pd.Series(
        np.where(rv.notna() & rv_ref.notna(), (rv > rv_ref).astype(float), np.nan), index=rv.index
    )

    # day D is judged on day D+1 at 08:00 UTC (last completed day only)
    out = pd.DataFrame(
        {
            "ema_fast": fast,
            "ema_slow": slow,
            "gap_pct": (fast / slow - 1) * 100,
            "trend": state,
            "rv_pct": rv * 100,
            "rv_ref_pct": rv_ref * 100,
            "vol_high": vol_high,
        }
    )
    out = out.reindex(out.index.union(rv.index)).sort_index()
    out["decision_day"] = out.index + pd.Timedelta(days=1)
    return out


def verdict(row) -> str:
    if pd.isna(row["trend"]):
        return "no data (EMA history too short)"
    if row["trend"] == -1:
        return "SELL side: trend clearly DOWN"
    if row["trend"] == 0:
        return "NO BUY: trend in the grey zone (gap smaller than the band)"
    if pd.isna(row["vol_high"]):
        return "NO BUY: volatility unknown (missing hourly data)"
    if row["vol_high"] == 0:
        return "NO BUY: trend UP but volatility NOT above its 20-day average"
    return "BUY SIGNAL: trend UP and volatility high"


def show(symbol: str, hourly: pd.DataFrame, daily: pd.DataFrame, today: pd.Timestamp) -> None:
    res = analyse(hourly, daily)
    res = res[res["decision_day"] <= today.floor("D")].tail(DAYS_TO_SHOW)
    print(f"\n=== {symbol} ===")
    print(f"hourly candles: {len(hourly)} (from {hourly['date'].iloc[0]:%Y-%m-%d %H:%M} to {hourly['date'].iloc[-1]:%Y-%m-%d %H:%M} UTC)")
    print(f"daily candles : {len(daily)} (last: {daily['date'].iloc[-1]:%Y-%m-%d})")
    print("morning decision | EMA gap | trend | vol yesterday vs 20d avg | verdict")
    for _, r in res.iterrows():
        trend = {1.0: "UP", 0.0: "grey", -1.0: "DOWN"}.get(r["trend"], "?")
        vol = f"{r['rv_pct']:.2f}% vs {r['rv_ref_pct']:.2f}%" if pd.notna(r["rv_pct"]) and pd.notna(r["rv_ref_pct"]) else "n/a"
        gap = f"{r['gap_pct']:+.2f}%" if pd.notna(r["gap_pct"]) else "n/a"
        print(f"{r['decision_day']:%a %Y-%m-%d} 08:00 | {gap:>7} | {trend:>5} | {vol:>24} | {verdict(r)}")


def fetch(exchange, symbol: str, timeframe: str) -> pd.DataFrame:
    rows = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=720)
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    return df[["date", "open", "high", "low", "close", "volume"]]


def main() -> None:
    import ccxt  # inside the Freqtrade container

    exchange = ccxt.kraken({"enableRateLimit": True})
    today = pd.Timestamp.now(tz="UTC")
    print(f"Now: {today:%Y-%m-%d %H:%M} UTC (the strategy decides at 08:00 and 21:00 UTC)")
    for symbol in ("BTC/EUR", "ETH/EUR"):
        try:
            show(symbol, fetch(exchange, symbol, "1h"), fetch(exchange, symbol, "1d"), today)
        except Exception as exc:  # network problem, etc.
            print(f"\n{symbol}: could not run the check ({exc})")
    print("\nA first buy needs 'BUY SIGNAL' on the morning line. 'UP' alone is not enough.")


if __name__ == "__main__":
    sys.exit(main())
