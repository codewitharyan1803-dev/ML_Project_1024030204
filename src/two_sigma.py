"""
Two Sigma Financial News (Market + News) Integration & UML501 ML Pipeline.
Demonstrates UML501 Data Integration across heterogeneous sources:
- `marketdata_sample.csv` (OHLC, volume, lagged market-residualized returns)
- `news_sample.csv` (Thomson Reuters sentiment, relevance, novelty, urgency)
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.models import evaluate_classification, evaluate_regression


@dataclass
class TwoSigmaResults:
    """Container for Two Sigma integrated data, models, and evaluation metrics."""

    merged_df: pd.DataFrame
    reg_metrics: pd.DataFrame
    cls_metrics: pd.DataFrame
    integration_report: Dict[str, int]


def load_and_integrate_two_sigma(market_csv: Path, news_csv: Path) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    UML501 Data Cleaning & Data Integration:
    Joins daily Market Data with aggregated daily News Sentiment on (date, assetName).
    """
    mkt = pd.read_csv(market_csv)
    news = pd.read_csv(news_csv)

    mkt["date"] = pd.to_datetime(mkt["time"], utc=True).dt.tz_convert(None).dt.normalize()
    news["date"] = pd.to_datetime(news["time"], utc=True).dt.tz_convert(None).dt.normalize()

    # Clean numeric market columns
    mkt_num = [
        "volume",
        "close",
        "open",
        "returnsClosePrevRaw1",
        "returnsOpenPrevRaw1",
        "returnsClosePrevMktres1",
        "returnsOpenPrevMktres1",
        "returnsClosePrevRaw10",
        "returnsOpenPrevRaw10",
        "returnsOpenNextMktres10",
    ]
    for col in mkt_num:
        if col in mkt.columns:
            mkt[col] = pd.to_numeric(mkt[col], errors="coerce")
    mkt[mkt_num] = mkt[mkt_num].fillna(0.0)

    # Aggregate News by (date, assetName)
    news_agg = (
        news.groupby(["date", "assetName"], as_index=False)
        .agg(
            sentimentPositive=("sentimentPositive", "mean"),
            sentimentNegative=("sentimentNegative", "mean"),
            sentimentNeutral=("sentimentNeutral", "mean"),
            relevance=("relevance", "mean"),
            urgency=("urgency", "mean"),
            noveltyCount24H=("noveltyCount24H", "mean"),
            news_count=("sentimentPositive", "count"),
        )
    )

    merged = pd.merge(mkt, news_agg, on=["date", "assetName"], how="left")
    news_matched = int(merged["news_count"].notna().sum())

    merged["sentimentPositive"] = merged["sentimentPositive"].fillna(0.0)
    merged["sentimentNegative"] = merged["sentimentNegative"].fillna(0.0)
    merged["sentimentNeutral"] = merged["sentimentNeutral"].fillna(1.0)
    merged["relevance"] = merged["relevance"].fillna(0.0)
    merged["urgency"] = merged["urgency"].fillna(0.0)
    merged["noveltyCount24H"] = merged["noveltyCount24H"].fillna(0.0)
    merged["news_count"] = merged["news_count"].fillna(0.0)
    merged["net_sentiment"] = merged["sentimentPositive"] - merged["sentimentNegative"]

    merged = merged.sort_values(["date", "assetCode"]).reset_index(drop=True)
    merged["target_dir"] = (merged["returnsOpenNextMktres10"] > 0).astype(int)

    report = {
        "market_rows": len(mkt),
        "news_rows": len(news),
        "merged_rows": len(merged),
        "rows_with_news": news_matched,
    }
    return merged, report


def run_two_sigma_pipeline(market_csv: Path, news_csv: Path, train_ratio: float = 0.8) -> TwoSigmaResults:
    """Run UML501 Regression, ANN, and Classification on integrated Two Sigma Market + News data."""
    merged, report = load_and_integrate_two_sigma(market_csv, news_csv)

    feature_cols: List[str] = [
        "volume",
        "returnsClosePrevRaw1",
        "returnsOpenPrevRaw1",
        "returnsClosePrevMktres1",
        "returnsOpenPrevMktres1",
        "returnsClosePrevRaw10",
        "returnsOpenPrevRaw10",
        "sentimentPositive",
        "sentimentNegative",
        "net_sentiment",
        "relevance",
        "news_count",
    ]

    split_idx = int(len(merged) * train_ratio)
    X = merged[feature_cols].to_numpy(dtype=np.float64)
    y_reg = merged["returnsOpenNextMktres10"].to_numpy(dtype=np.float64)
    y_cls = merged["target_dir"].to_numpy(dtype=int)

    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train_reg, y_test_reg = y_reg[:split_idx], y_reg[split_idx:]
    y_train_cls, y_test_cls = y_cls[:split_idx], y_cls[split_idx:]

    std_scaler = StandardScaler()
    X_train_std = std_scaler.fit_transform(X_train)
    X_test_std = std_scaler.transform(X_test)

    norm_scaler = MinMaxScaler()
    X_train_norm = norm_scaler.fit_transform(X_train)
    X_test_norm = norm_scaler.transform(X_test)

    # Regression & ANN Models
    reg_models = {
        "Multiple Linear Regression": LinearRegression(),
        "Ridge Regression (L2)": Ridge(alpha=1.0, random_state=42),
        "Lasso Regression (L1)": Lasso(alpha=0.001, max_iter=5000, random_state=42),
    }
    reg_rows = []
    for name, model in reg_models.items():
        model.fit(X_train_std, y_train_reg)
        preds = model.predict(X_test_std)
        reg_rows.append({"Model": name, **evaluate_regression(y_test_reg, preds)})

    ann = MLPRegressor(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        max_iter=600,
        early_stopping=True,
        random_state=42,
    )
    ann.fit(X_train_norm, y_train_reg)
    ann_preds = ann.predict(X_test_norm)
    reg_rows.append({"Model": "ANN (MLP - ReLU)", **evaluate_regression(y_test_reg, ann_preds)})
    reg_metrics = pd.DataFrame(reg_rows).sort_values("RMSE").reset_index(drop=True)

    # Classification Models (Predicting Positive vs Negative 10-day Return)
    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree (Entropy)": DecisionTreeClassifier(criterion="entropy", max_depth=5, random_state=42),
        "Decision Tree (Gini)": DecisionTreeClassifier(criterion="gini", max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42),
        "Naive Bayes": GaussianNB(),
        "K-Nearest Neighbours (K-NN)": KNeighborsClassifier(n_neighbors=7),
        "Support Vector Machine (SVM)": SVC(kernel="rbf", C=1.0, random_state=42),
    }
    cls_rows = []
    for name, clf in classifiers.items():
        clf.fit(X_train_std, y_train_cls)
        preds = clf.predict(X_test_std)
        cls_rows.append({"Model": name, **evaluate_classification(y_test_cls, preds)})
    cls_metrics = pd.DataFrame(cls_rows).sort_values("Accuracy", ascending=False).reset_index(drop=True)

    return TwoSigmaResults(
        merged_df=merged,
        reg_metrics=reg_metrics,
        cls_metrics=cls_metrics,
        integration_report=report,
    )
