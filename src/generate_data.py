"""
Deterministic dataset generator matching the exact schema of DataFlair's
Stock Price Prediction tutorial (`NSE-TATAGLOBAL.csv` and `stock_data.csv`).
"""

from pathlib import Path
from typing import Tuple
import numpy as np
import pandas as pd


def generate_nse_tataglobal(
    output_path: Path,
    n_days: int = 1235,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate realistic historical NSE-TATAGLOBAL stock data."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end="2018-10-08", periods=n_days)

    # Geometric Brownian Motion with mean-reverting drift & regime shifts
    # resembling Tata Global Beverages (NSE: TATAGLOBAL) ~120 -> ~320 INR
    price = 125.0
    closes = []
    for i in range(n_days):
        trend = 0.0006 if i < 700 else (0.0011 if i < 1050 else -0.0004)
        shock = rng.normal(loc=trend, scale=0.018)
        price = max(50.0, price * np.exp(shock))
        closes.append(round(price, 2))

    close_arr = np.array(closes)
    open_arr = np.round(close_arr * (1 + rng.normal(0.0, 0.006, n_days)), 2)
    spread = np.abs(rng.normal(0.012, 0.006, n_days))
    high_arr = np.round(np.maximum(open_arr, close_arr) * (1 + spread), 2)
    low_arr = np.round(np.minimum(open_arr, close_arr) * (1 - spread), 2)
    last_arr = np.round(close_arr + rng.normal(0.0, 0.35, n_days), 2)

    volume = rng.integers(800_000, 6_500_000, size=n_days)
    turnover_lacs = np.round((close_arr * volume) / 100_000.0, 2)

    df = pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m-%d"),
            "Open": open_arr,
            "High": high_arr,
            "Low": low_arr,
            "Last": last_arr,
            "Close": close_arr,
            "Total Trade Quantity": volume,
            "Turnover (Lacs)": turnover_lacs,
        }
    )

    # Inject a few realistic missing values to demonstrate UML501 Data Cleaning
    df.loc[15, "Open"] = np.nan
    df.loc[42, "Total Trade Quantity"] = np.nan

    # Store newest-first just like the original Quandl NSE-TATAGLOBAL.csv
    df = df.iloc[::-1].reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def generate_multi_stock_data(
    output_path: Path,
    n_days: int = 1000,
    seed: int = 101,
) -> pd.DataFrame:
    """Generate multi-stock dataset (AAPL, FB, MSFT, TSLA) for Tab 2 of stock_app.py."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end="2018-10-08", periods=n_days)

    configs = {
        "AAPL": (110.0, 0.0007, 0.015, 25_000_000),
        "FB": (95.0, 0.0008, 0.019, 18_000_000),
        "MSFT": (55.0, 0.0009, 0.014, 22_000_000),
        "TSLA": (210.0, 0.0005, 0.028, 8_000_000),
    }

    frames = []
    for ticker, (start_p, drift, vol, base_v) in configs.items():
        p = start_p
        closes = []
        for _ in range(n_days):
            p = max(10.0, p * np.exp(rng.normal(drift, vol)))
            closes.append(p)
        c_arr = np.array(closes)
        high_arr = np.round(c_arr * (1 + np.abs(rng.normal(0.012, 0.006, n_days))), 2)
        low_arr = np.round(c_arr * (1 - np.abs(rng.normal(0.012, 0.006, n_days))), 2)
        volumes = (base_v * rng.uniform(0.6, 1.8, n_days)).astype(int)

        frames.append(
            pd.DataFrame(
                {
                    "Date": dates.strftime("%Y-%m-%d"),
                    "High": high_arr,
                    "Low": low_arr,
                    "Volume": volumes,
                    "Stock": ticker,
                }
            )
        )

    multi_df = pd.concat(frames, ignore_index=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    multi_df.to_csv(output_path, index=False)
    return multi_df


def generate_two_sigma_samples(
    market_path: Path,
    news_path: Path,
    n_days: int = 250,
    seed: int = 77,
) -> Tuple[Path, Path]:
    """
    Generate schema-exact Two Sigma Financial News sample datasets
    (`marketdata_sample.csv` and `news_sample.csv`) matching Kaggle's
    two-sigma-financial-news competition schema.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end="2018-10-08", periods=n_days)

    assets = [
        ("AAPL.O", "Apple Inc", 180.0),
        ("MSFT.O", "Microsoft Corp", 105.0),
        ("GOOGL.O", "Alphabet Inc", 1120.0),
        ("AMZN.O", "Amazon.com Inc", 1650.0),
        ("TSLA.O", "Tesla Inc", 290.0),
    ]

    mkt_rows = []
    news_rows = []
    headlines_pos = [
        "{name} beats quarterly earnings expectations on strong cloud and services growth",
        "{name} announces major AI partnership and raises full-year guidance",
        "Analysts upgrade {name} following record quarterly revenue",
    ]
    headlines_neg = [
        "{name} faces supply chain headwinds and margin pressure",
        "Regulatory inquiry weighs on {name} shares in afternoon trading",
        "{name} misses analyst delivery estimates amid softer demand",
    ]
    headlines_neu = [
        "{name} schedules annual shareholder meeting for next month",
        "{name} files routine quarterly report with securities regulators",
    ]

    for code, name, base_p in assets:
        p = base_p
        closes = []
        opens = []
        vols = []
        for _ in range(n_days):
            ret = rng.normal(0.0005, 0.016)
            o = round(p * (1 + rng.normal(0.0, 0.004)), 2)
            p = max(10.0, round(p * np.exp(ret), 2))
            opens.append(o)
            closes.append(p)
            vols.append(float(rng.integers(1_500_000, 18_000_000)))

        c_s = pd.Series(closes)
        o_s = pd.Series(opens)
        r_c1 = c_s.pct_change().fillna(0.0)
        r_o1 = o_s.pct_change().fillna(0.0)
        r_c10 = c_s.pct_change(10).fillna(0.0)
        r_o10 = o_s.pct_change(10).fillna(0.0)
        # Future 10-day market-residualized return target
        next_o10 = (o_s.shift(-10) / o_s - 1.0).fillna(0.0) - rng.normal(0.0, 0.005, n_days)

        for i, dt in enumerate(dates):
            ts_mkt = dt.strftime("%Y-%m-%d 22:00:00+00:00")
            # Correlate news sentiment slightly with future return (signal for ML)
            sent_bias = float(np.clip(next_o10.iloc[i] * 6.0 + rng.normal(0, 0.25), -1.0, 1.0))
            if sent_bias > 0.15:
                s_pos = round(float(rng.uniform(0.55, 0.90)), 4)
                s_neg = round(float(rng.uniform(0.02, 0.15)), 4)
                s_cls = 1
                hl = rng.choice(headlines_pos).format(name=name)
            elif sent_bias < -0.15:
                s_pos = round(float(rng.uniform(0.02, 0.15)), 4)
                s_neg = round(float(rng.uniform(0.55, 0.90)), 4)
                s_cls = -1
                hl = rng.choice(headlines_neg).format(name=name)
            else:
                s_pos = round(float(rng.uniform(0.15, 0.35)), 4)
                s_neg = round(float(rng.uniform(0.15, 0.35)), 4)
                s_cls = 0
                hl = rng.choice(headlines_neu).format(name=name)
            s_neu = round(max(0.0, 1.0 - s_pos - s_neg), 4)

            mkt_rows.append(
                {
                    "time": ts_mkt,
                    "assetCode": code,
                    "assetName": name,
                    "universe": 1.0,
                    "volume": vols[i],
                    "close": closes[i],
                    "open": opens[i],
                    "returnsClosePrevRaw1": round(float(r_c1.iloc[i]), 6),
                    "returnsOpenPrevRaw1": round(float(r_o1.iloc[i]), 6),
                    "returnsClosePrevMktres1": round(float(r_c1.iloc[i] * 0.85), 6),
                    "returnsOpenPrevMktres1": round(float(r_o1.iloc[i] * 0.85), 6),
                    "returnsClosePrevRaw10": round(float(r_c10.iloc[i]), 6),
                    "returnsOpenPrevRaw10": round(float(r_o10.iloc[i]), 6),
                    "returnsClosePrevMktres10": round(float(r_c10.iloc[i] * 0.85), 6),
                    "returnsOpenPrevMktres10": round(float(r_o10.iloc[i] * 0.85), 6),
                    "returnsOpenNextMktres10": round(float(next_o10.iloc[i]), 6),
                }
            )

            # Emit news for ~75% of asset-days
            if rng.random() < 0.75:
                ts_news = dt.strftime("%Y-%m-%d 14:30:00+00:00")
                news_rows.append(
                    {
                        "time": ts_news,
                        "sourceTimestamp": ts_news,
                        "firstCreated": ts_news,
                        "sourceId": f"SRC_{code}_{i}",
                        "headline": hl,
                        "urgency": int(rng.choice([1, 3])),
                        "takeSequence": 1,
                        "provider": str(rng.choice(["RTRS", "BSW", "PRN"])),
                        "subjects": "EQUITY TECH",
                        "audiences": "CNR",
                        "bodySize": int(rng.integers(350, 2400)),
                        "companyCount": 1,
                        "headlineTag": "",
                        "marketCommentary": False,
                        "sentenceCount": int(rng.integers(5, 25)),
                        "wordCount": int(rng.integers(80, 420)),
                        "assetCodes": f"{{'{code}'}}",
                        "assetName": name,
                        "firstMentionSentence": 1,
                        "relevance": round(float(rng.uniform(0.5, 1.0)), 4),
                        "noveltyCount24H": int(rng.integers(0, 4)),
                        "noveltyCount7D": int(rng.integers(1, 10)),
                        "volumeCounts24H": int(rng.integers(1, 8)),
                        "volumeCounts7D": int(rng.integers(3, 25)),
                        "sentimentNegative": s_neg,
                        "sentimentNeutral": s_neu,
                        "sentimentPositive": s_pos,
                        "sentimentClass": s_cls,
                    }
                )

    market_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(mkt_rows).to_csv(market_path, index=False)
    pd.DataFrame(news_rows).to_csv(news_path, index=False)
    return market_path, news_path


def ensure_datasets(data_dir: Path) -> Tuple[Path, Path]:
    """Ensure all datasets exist and return primary NSE & Multi-Stock paths."""
    nse_path = data_dir / "NSE-TATAGLOBAL.csv"
    multi_path = data_dir / "stock_data.csv"
    ts_market = data_dir / "marketdata_sample.csv"
    ts_news = data_dir / "news_sample.csv"
    if not nse_path.exists():
        generate_nse_tataglobal(nse_path)
    if not multi_path.exists():
        generate_multi_stock_data(multi_path)
    if not ts_market.exists() or not ts_news.exists():
        generate_two_sigma_samples(ts_market, ts_news)
    return nse_path, multi_path


if __name__ == "__main__":
    base_data = Path(__file__).resolve().parent.parent / "data"
    nse_p, multi_p = ensure_datasets(base_data)
    print(f"Generated {nse_p} and {multi_p}")
