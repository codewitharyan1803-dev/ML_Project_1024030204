"""
UML501 Data Pre-processing Module
Implements:
- Data Cleaning (missing values, duplicates, chronological sorting)
- Data Integration & Transformation (lagged OHLCV, moving averages, volatility)
- Data Reduction (correlation & variance filtering, PCA)
- Feature Scaling (Normalization via MinMaxScaler & Standardization via StandardScaler)
- Splitting dataset into Training and Testing set (chronological 80/20 split)
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler


@dataclass
class PreparedDataset:
    """Container for cleaned, transformed, scaled, and split stock data."""

    raw_df: pd.DataFrame
    feature_df: pd.DataFrame
    feature_names: List[str]
    dates_train: pd.Series
    dates_test: pd.Series
    X_train_raw: np.ndarray
    X_test_raw: np.ndarray
    X_train_norm: np.ndarray
    X_test_norm: np.ndarray
    X_train_std: np.ndarray
    X_test_std: np.ndarray
    y_train_reg: np.ndarray
    y_test_reg: np.ndarray
    y_train_cls: np.ndarray
    y_test_cls: np.ndarray
    minmax_scaler: MinMaxScaler
    std_scaler: StandardScaler
    target_scaler: MinMaxScaler
    pca_2d: np.ndarray
    cleaning_report: Dict[str, int]


def clean_stock_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    UML501 Data Cleaning:
    - Parse Date column and sort chronologically
    - Remove duplicate dates
    - Impute missing values using forward-fill then column median
    """
    cleaned = df.copy()
    initial_rows = len(cleaned)
    missing_before = int(cleaned.isna().sum().sum())

    cleaned["Date"] = pd.to_datetime(cleaned["Date"])
    cleaned = cleaned.drop_duplicates(subset=["Date"]).sort_values("Date").reset_index(drop=True)
    duplicates_removed = initial_rows - len(cleaned)

    numeric_cols = cleaned.select_dtypes(include=[np.number]).columns.tolist()
    cleaned[numeric_cols] = cleaned[numeric_cols].ffill().bfill()
    for col in numeric_cols:
        if cleaned[col].isna().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    missing_after = int(cleaned.isna().sum().sum())

    report = {
        "initial_rows": initial_rows,
        "final_rows": len(cleaned),
        "duplicates_removed": duplicates_removed,
        "missing_imputed": missing_before - missing_after,
    }
    return cleaned, report


def transform_and_integrate_features(cleaned_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    UML501 Data Integration & Data Transformation:
    Creates strictly causal (t-1 and earlier) lag features, rolling averages,
    and volatility indicators to predict day t's Close price and Direction.
    """
    feat = cleaned_df[["Date", "Open", "High", "Low", "Close", "Total Trade Quantity"]].copy()

    # Lagged price & volume features (no future leakage)
    feat["Close_lag1"] = feat["Close"].shift(1)
    feat["Close_lag2"] = feat["Close"].shift(2)
    feat["Close_lag3"] = feat["Close"].shift(3)
    feat["Close_lag5"] = feat["Close"].shift(5)
    feat["Open_lag1"] = feat["Open"].shift(1)
    feat["High_lag1"] = feat["High"].shift(1)
    feat["Low_lag1"] = feat["Low"].shift(1)
    feat["Volume_lag1"] = feat["Total Trade Quantity"].shift(1)

    # Rolling statistics shifted by 1 day
    feat["MA_5"] = feat["Close"].shift(1).rolling(window=5).mean()
    feat["MA_10"] = feat["Close"].shift(1).rolling(window=10).mean()
    feat["Volatility_5"] = feat["Close"].shift(1).rolling(window=5).std()
    feat["Daily_Return_lag1"] = feat["Close"].pct_change().shift(1)
    feat["HL_Spread_lag1"] = (feat["High_lag1"] - feat["Low_lag1"]) / feat["Close_lag1"]

    # Classification target: 1 if Close[t] > Close[t-1], else 0
    feat["Direction"] = (feat["Close"] > feat["Close_lag1"]).astype(int)

    feat = feat.dropna().reset_index(drop=True)

    feature_names = [
        "Close_lag1",
        "Close_lag2",
        "Close_lag3",
        "Close_lag5",
        "Open_lag1",
        "High_lag1",
        "Low_lag1",
        "Volume_lag1",
        "MA_5",
        "MA_10",
        "Volatility_5",
        "Daily_Return_lag1",
        "HL_Spread_lag1",
    ]
    return feat, feature_names


def prepare_stock_dataset(
    csv_path: str,
    train_ratio: float = 0.8,
) -> PreparedDataset:
    """
    End-to-end UML501 Data Pre-processing pipeline:
    Cleaning -> Integration & Transformation -> Splitting -> Feature Scaling -> PCA Reduction.
    """
    raw_df = pd.read_csv(csv_path)
    cleaned_df, cleaning_report = clean_stock_data(raw_df)
    feature_df, feature_names = transform_and_integrate_features(cleaned_df)

    split_idx = int(len(feature_df) * train_ratio)

    X = feature_df[feature_names].to_numpy(dtype=np.float64)
    y_reg = feature_df["Close"].to_numpy(dtype=np.float64)
    y_cls = feature_df["Direction"].to_numpy(dtype=int)
    dates = feature_df["Date"]

    X_train_raw, X_test_raw = X[:split_idx], X[split_idx:]
    y_train_reg, y_test_reg = y_reg[:split_idx], y_reg[split_idx:]
    y_train_cls, y_test_cls = y_cls[:split_idx], y_cls[split_idx:]
    dates_train, dates_test = dates.iloc[:split_idx].reset_index(drop=True), dates.iloc[split_idx:].reset_index(drop=True)

    # UML501 Feature Scaling: Normalization (MinMaxScaler) & Standardization (StandardScaler)
    minmax_scaler = MinMaxScaler(feature_range=(0, 1))
    X_train_norm = minmax_scaler.fit_transform(X_train_raw)
    X_test_norm = minmax_scaler.transform(X_test_raw)

    std_scaler = StandardScaler()
    X_train_std = std_scaler.fit_transform(X_train_raw)
    X_test_std = std_scaler.transform(X_test_raw)

    target_scaler = MinMaxScaler(feature_range=(0, 1))
    target_scaler.fit(y_train_reg.reshape(-1, 1))

    # UML501 Data Reduction: 2D PCA projection on standardized features
    pca = PCA(n_components=2, random_state=42)
    pca_train = pca.fit_transform(X_train_std)
    pca_test = pca.transform(X_test_std)
    pca_2d = np.vstack([pca_train, pca_test])

    return PreparedDataset(
        raw_df=cleaned_df,
        feature_df=feature_df,
        feature_names=feature_names,
        dates_train=dates_train,
        dates_test=dates_test,
        X_train_raw=X_train_raw,
        X_test_raw=X_test_raw,
        X_train_norm=X_train_norm,
        X_test_norm=X_test_norm,
        X_train_std=X_train_std,
        X_test_std=X_test_std,
        y_train_reg=y_train_reg,
        y_test_reg=y_test_reg,
        y_train_cls=y_train_cls,
        y_test_cls=y_test_cls,
        minmax_scaler=minmax_scaler,
        std_scaler=std_scaler,
        target_scaler=target_scaler,
        pca_2d=pca_2d,
        cleaning_report=cleaning_report,
    )
