"""
Automated Pytest suite for the UML501 Stock Price Prediction project.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.generate_data import ensure_datasets
from src.models import (
    predict_next_day,
    run_apriori_market_rules,
    run_clustering_models,
    train_classification_models,
    train_regression_and_ann_models,
)
from src.preprocessing import prepare_stock_dataset
from src.two_sigma import run_two_sigma_pipeline
from train import run_pipeline


def test_data_generation_and_preprocessing(tmp_path: Path):
    nse_path, multi_path = ensure_datasets(tmp_path / "data")
    assert nse_path.exists()
    assert multi_path.exists()

    ds = prepare_stock_dataset(str(nse_path), train_ratio=0.8)
    assert ds.cleaning_report["missing_imputed"] >= 2
    assert len(ds.X_train_norm) > len(ds.X_test_norm)
    # Chronological split check: all train dates strictly before test dates
    assert ds.dates_train.max() < ds.dates_test.min()
    # MinMaxScaler bounds check on training set
    assert ds.X_train_norm.min() >= 0.0 - 1e-9
    assert ds.X_train_norm.max() <= 1.0 + 1e-9


def test_uml501_models_and_metrics(tmp_path: Path):
    nse_path, _ = ensure_datasets(tmp_path / "data")
    ds = prepare_stock_dataset(str(nse_path), train_ratio=0.8)

    reg_models, reg_preds, reg_metrics = train_regression_and_ann_models(ds)
    assert len(reg_models) == 7
    assert {"RMSE", "MAE", "Correlation", "R2"}.issubset(reg_metrics.columns)
    assert reg_metrics.iloc[0]["R2"] > 0.85

    cls_models, cls_metrics = train_classification_models(ds)
    assert len(cls_models) == 7
    assert {"Accuracy", "Sensitivity (Recall)", "Specificity", "Precision", "F1"}.issubset(cls_metrics.columns)

    cluster_df = run_clustering_models(ds)
    assert {"KMeans_Cluster", "Hierarchical_Cluster", "DBSCAN_Cluster"}.issubset(cluster_df.columns)
    assert len(cluster_df) == len(ds.feature_df)

    rules_df = run_apriori_market_rules(ds)
    assert {"Antecedent (If)", "Consequent (Then)", "Support", "Confidence", "Lift"}.issubset(rules_df.columns)
    assert len(rules_df) > 0

    live = predict_next_day(ds, reg_models, cls_models, "ANN (MLP - ReLU)", "Random Forest", 220.0, 218.0, 222.0, 217.0, 2_000_000)
    assert live["predicted_close"] > 0
    assert live["direction"] in ("UP", "DOWN")


def test_end_to_end_train_pipeline(tmp_path: Path):
    res = run_pipeline(base_dir=tmp_path)
    assert (tmp_path / "artifacts" / "regression_metrics.csv").exists()
    assert (tmp_path / "artifacts" / "classification_metrics.csv").exists()
    assert (tmp_path / "artifacts" / "association_rules.csv").exists()
    assert (tmp_path / "artifacts" / "actual_vs_predicted.png").exists()
    assert (tmp_path / "artifacts" / "model_comparison.png").exists()
    assert (tmp_path / "models" / "best_model.pkl").exists()
    assert res["best_model"] in res["reg_metrics"]["Model"].values


def test_two_sigma_integration_pipeline(tmp_path: Path):
    ensure_datasets(tmp_path / "data")
    ts_res = run_two_sigma_pipeline(
        tmp_path / "data" / "marketdata_sample.csv",
        tmp_path / "data" / "news_sample.csv",
    )
    assert ts_res.integration_report["rows_with_news"] > 0
    assert len(ts_res.reg_metrics) == 4
    assert len(ts_res.cls_metrics) == 7
    assert ts_res.cls_metrics.iloc[0]["Accuracy"] > 0.55
