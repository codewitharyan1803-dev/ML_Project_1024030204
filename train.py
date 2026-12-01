"""
End-to-end CLI training & evaluation script for the UML501 Stock Price Prediction project.
Mirrors DataFlair's Stock Price Prediction workflow using strictly UML501 syllabus topics.
"""

import pickle
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.generate_data import ensure_datasets
from src.models import (
    run_apriori_market_rules,
    run_clustering_models,
    train_classification_models,
    train_regression_and_ann_models,
)
from src.preprocessing import prepare_stock_dataset


def run_pipeline(base_dir: Path | None = None) -> dict:
    """Execute data generation, preprocessing, training, evaluation, and artifact export."""
    root = base_dir or Path(__file__).resolve().parent
    data_dir = root / "data"
    models_dir = root / "models"
    artifacts_dir = root / "artifacts"
    models_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    nse_path, _ = ensure_datasets(data_dir)
    dataset = prepare_stock_dataset(str(nse_path), train_ratio=0.8)

    reg_models, reg_preds, reg_metrics = train_regression_and_ann_models(dataset)
    _, cls_metrics = train_classification_models(dataset)
    cluster_df = run_clustering_models(dataset)
    rules_df = run_apriori_market_rules(dataset)

    # Save metrics, predictions & association rules
    reg_metrics.to_csv(artifacts_dir / "regression_metrics.csv", index=False)
    cls_metrics.to_csv(artifacts_dir / "classification_metrics.csv", index=False)
    cluster_df.to_csv(artifacts_dir / "clusters.csv", index=False)
    rules_df.to_csv(artifacts_dir / "association_rules.csv", index=False)

    pred_df = pd.DataFrame({"Date": dataset.dates_test, "Actual_Close": dataset.y_test_reg})
    for name, vals in reg_preds.items():
        pred_df[name] = vals
    pred_df.to_csv(artifacts_dir / "predictions.csv", index=False)

    # Save best regression model + scalers
    best_model_name = reg_metrics.iloc[0]["Model"]
    with open(models_dir / "best_model.pkl", "wb") as f:
        pickle.dump(
            {
                "model_name": best_model_name,
                "model": reg_models[best_model_name],
                "minmax_scaler": dataset.minmax_scaler,
                "std_scaler": dataset.std_scaler,
                "feature_names": dataset.feature_names,
            },
            f,
        )

    # DataFlair-style Matplotlib comparison plot
    plt.figure(figsize=(14, 6))
    plt.plot(dataset.dates_train, dataset.y_train_reg, label="Training Data (Actual Close)", color="#1f77b4")
    plt.plot(dataset.dates_test, dataset.y_test_reg, label="Validation Data (Actual Close)", color="#2ca02c")
    plt.plot(
        dataset.dates_test,
        reg_preds[best_model_name],
        label=f"Predicted Close ({best_model_name})",
        color="#d62728",
        linestyle="--",
    )
    plt.title(f"NSE-TATAGLOBAL Stock Price Prediction ({best_model_name})")
    plt.xlabel("Date")
    plt.ylabel("Close Price (INR)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(artifacts_dir / "actual_vs_predicted.png", dpi=150)
    plt.close()

    # Side-by-side UML501 Model Comparison Chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    ax1.barh(reg_metrics["Model"], reg_metrics["RMSE"], color="#2563eb")
    ax1.set_title("Regression & ANN Comparison (Lower RMSE is Better)")
    ax1.set_xlabel("RMSE (INR)")
    ax1.invert_yaxis()
    ax1.grid(axis="x", alpha=0.3)

    ax2.barh(cls_metrics["Model"], cls_metrics["Accuracy"] * 100, color="#16a34a")
    ax2.set_title("Classification Comparison (Next-Day Direction Accuracy)")
    ax2.set_xlabel("Accuracy (%)")
    ax2.invert_yaxis()
    ax2.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(artifacts_dir / "model_comparison.png", dpi=150)
    plt.close()

    return {
        "cleaning_report": dataset.cleaning_report,
        "best_model": best_model_name,
        "reg_metrics": reg_metrics,
        "cls_metrics": cls_metrics,
        "cluster_df": cluster_df,
        "rules_df": rules_df,
    }


if __name__ == "__main__":
    results = run_pipeline()
    print("=== UML501 Data Cleaning Report ===")
    for k, v in results["cleaning_report"].items():
        print(f"  {k}: {v}")
    print(f"\nBest Regression Model (by RMSE): {results['best_model']}")
    print("\n=== Regression & ANN Model Evaluation ===")
    print(results["reg_metrics"].to_string(index=False))
    print("\n=== Classification Model Evaluation (Next-Day Direction) ===")
    print(results["cls_metrics"].to_string(index=False))
