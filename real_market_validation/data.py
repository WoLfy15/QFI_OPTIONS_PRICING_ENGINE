"""
real_market_validation/data.py

Loads the real market data fetched for this session (see
../data/DATA_SOURCES.md for exact sources and retrieval dates) and
derives what the rest of this module needs: an aligned SP500/VIX
daily panel, rolling realized vol, the implied-minus-realized "vol
risk premium", and the real "today" snapshot used for the live
validation / local-vol demo.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from pricing_engine.market_data.contract import MarketSmilePoint

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# ---------------------------------------------------------------------
# "Today" snapshot -- every value here is real and dated. See
# ../data/DATA_SOURCES.md for the exact source of each number.
# ---------------------------------------------------------------------
TODAY_DATE = "2026-08-18"
TODAY_SPOT = 7691.76          # real: SPX close, Yahoo Finance
TODAY_VIX = 15.75             # real: Cboe VIX close, Yahoo Finance (cross-checked, see DATA_SOURCES.md)
RISK_FREE_RATE = 0.0379       # real: 3M T-bill secondary yield, tradingeconomics.com / FRED DTB3
DIVIDEND_YIELD = 0.0105       # real: S&P 500 trailing weighted dividend yield, GuruFocus/multpl (both ~1.04-1.07%)


def load_market_panel() -> pd.DataFrame:
    """Real S&P 500 + VIX daily closes, inner-joined on date. Both
    series are exactly as downloaded -- see DATA_SOURCES.md. Returns a
    DataFrame indexed by date with columns ['S', 'VIX', 'log_ret',
    'rv21', 'iv', 'premium'] where 'premium' = iv - rv21 is the real,
    realized "implied minus realized" volatility risk premium."""
    sp = pd.read_csv(DATA_DIR / "sp500_fred_2016_2026.csv", parse_dates=["observation_date"])
    sp = sp.rename(columns={"observation_date": "date", "SP500": "S"}).set_index("date")
    sp["S"] = pd.to_numeric(sp["S"], errors="coerce")

    vix = pd.read_csv(DATA_DIR / "vix_cboe_1990_2026.csv", parse_dates=["DATE"])
    vix = vix.rename(columns={"DATE": "date", "CLOSE": "VIX"}).set_index("date")[["VIX"]]

    df = sp.join(vix, how="inner").dropna()
    df["log_ret"] = np.log(df["S"] / df["S"].shift(1))
    df["rv21"] = df["log_ret"].rolling(21).std(ddof=1) * math.sqrt(252)
    df["iv"] = df["VIX"] / 100.0
    df["premium"] = df["iv"] - df["rv21"]
    return df.dropna()


@dataclass
class SmileAnchor:
    """One maturity's smile inputs. `atm_is_real` flags whether the
    ATM level itself is a real market print (True for every slice we
    build: it is always seeded from real VIX) vs. the wing shape,
    which is a documented, labeled approximation -- see
    DATA_SOURCES.md, "What is genuinely real vs. a documented
    approximation"."""

    expiry_years: float
    atm_vol: float
    atm_is_real: bool
    skew_note: str


def todays_smile_points(spot: float = TODAY_SPOT, atm_vol: float = TODAY_VIX / 100.0) -> List[List[MarketSmilePoint]]:
    """Builds two maturity slices (1M, 3M) anchored on the REAL current
    VIX level, with a typical/documented equity-index skew shape
    applied around that real ATM level (index puts trade rich to
    calls; this shape is a stylized fact from the literature, not a
    scraped strike-by-strike chain -- flagged in DATA_SOURCES.md and
    in the validation report). The 3M slice uses a small, typical
    contango bump over the 1M level (also documented, not scraped).

    Returns [points_1m, points_3m], each a list of MarketSmilePoint
    ready for SmileSlice.fit(...).
    """
    moneyness = [0.90, 0.95, 1.00, 1.05, 1.10]
    # Typical SPX-style skew: puts (low moneyness) richer, calls (high
    # moneyness) cheaper, roughly linear-in-moneyness near the money.
    # Slope chosen to match the well-documented "a few vol points per
    # 10% moneyness" shape of the SPX skew -- illustrative, not fitted
    # to a live chain.
    skew_bumps = [0.045, 0.018, 0.0, -0.014, -0.024]

    def _slice(T: float, atm: float) -> List[MarketSmilePoint]:
        return [
            MarketSmilePoint(strike=round(spot * m, 2), expiry_years=T, implied_vol=max(atm + b, 0.02))
            for m, b in zip(moneyness, skew_bumps)
        ]

    pts_1m = _slice(T=30 / 365, atm=atm_vol)
    pts_3m = _slice(T=90 / 365, atm=atm_vol + 0.006)  # small, typical contango bump
    return [pts_1m, pts_3m]
