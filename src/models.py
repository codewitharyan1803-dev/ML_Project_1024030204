"""
UML501 Machine Learning Models & Evaluation Module
Strictly uses only topics from the UML501 syllabus:
- Regression: Simple Linear, Multiple Linear, Polynomial, Ridge, Lasso
- Artificial Neural Network (ANN): MLPRegressor (ReLU & Tanh activations)
- Regression Metrics: RMSE, MAE, Correlation (Pearson r), R-Square
- Classification: Logistic Regression, Decision Tree (Information Gain & Gini),
  Random Forest, Naive Bayes, K-NN, SVM
- Classification Metrics: Sensitivity, Specificity, Precision, Recall, Accuracy, F1
- Clustering: Partitioned (K-Means), Hierarchical (Agglomerative), Density-based (DBSCAN)
"""

from typing import Any, Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import PreparedDataset


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute UML501 Regression Metrics: RMSE, MAE, Correlation, and R-Square."""
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    if np.std(y_pred) == 0 or np.std(y_true) == 0:
        corr = 0.0
    else:
        corr = float(np.corrcoef(y_true, y_pred)[0, 1])
    return {
        "RMSE": round(rmse, 4),
        "MAE": round(mae, 4),
        "Correlation": round(corr, 4),
        "R2": round(r2, 4),
    }


def evaluate_classification(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute UML501 Classification Metrics: Sensitivity, Specificity, Precision, Recall, F1, Accuracy."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    sensitivity = float(recall_score(y_true, y_pred, zero_division=0))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    return {
        "Accuracy": round(acc, 4),
        "Sensitivity (Recall)": round(sensitivity, 4),
        "Specificity": round(specificity, 4),
        "Precision": round(precision, 4),
        "F1": round(f1, 4),
    }


def train_regression_and_ann_models(
    data: PreparedDataset,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray], pd.DataFrame]:
    """
    Train all UML501 Regression models + Feed-Forward ANN (MLPRegressor).
    Returns trained model objects, test-set predictions, and metrics DataFrame.
    """
    models: Dict[str, Any] = {}
    predictions: Dict[str, np.ndarray] = {}
    metrics_rows = []

    # 1. Simple Linear Regression (using only Close_lag1)
    slr = LinearRegression()
    slr.fit(data.X_train_std[:, [0]], data.y_train_reg)
    slr_pred = slr.predict(data.X_test_std[:, [0]])
    models["Simple Linear Regression"] = slr
    predictions["Simple Linear Regression"] = slr_pred
    metrics_rows.append({"Model": "Simple Linear Regression", **evaluate_regression(data.y_test_reg, slr_pred)})

    # 2. Multiple Linear Regression
    mlr = LinearRegression()
    mlr.fit(data.X_train_std, data.y_train_reg)
    mlr_pred = mlr.predict(data.X_test_std)
    models["Multiple Linear Regression"] = mlr
    predictions["Multiple Linear Regression"] = mlr_pred
    metrics_rows.append({"Model": "Multiple Linear Regression", **evaluate_regression(data.y_test_reg, mlr_pred)})

    # 3. Polynomial Regression (Degree 2 + Ridge regularization for stability)
    poly_pipe = Pipeline(
        [
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("ridge", Ridge(alpha=10.0, random_state=42)),
        ]
    )
    poly_pipe.fit(data.X_train_std, data.y_train_reg)
    poly_pred = poly_pipe.predict(data.X_test_std)
    models["Polynomial Regression (Deg 2)"] = poly_pipe
    predictions["Polynomial Regression (Deg 2)"] = poly_pred
    metrics_rows.append({"Model": "Polynomial Regression (Deg 2)", **evaluate_regression(data.y_test_reg, poly_pred)})

    # 4. Ridge Regularization (L2)
    ridge = Ridge(alpha=1.0, random_state=42)
    ridge.fit(data.X_train_std, data.y_train_reg)
    ridge_pred = ridge.predict(data.X_test_std)
    models["Ridge Regression (L2)"] = ridge
    predictions["Ridge Regression (L2)"] = ridge_pred
    metrics_rows.append({"Model": "Ridge Regression (L2)", **evaluate_regression(data.y_test_reg, ridge_pred)})

    # 5. Lasso Regularization (L1)
    lasso = Lasso(alpha=0.1, max_iter=5000, random_state=42)
    lasso.fit(data.X_train_std, data.y_train_reg)
    lasso_pred = lasso.predict(data.X_test_std)
    models["Lasso Regression (L1)"] = lasso
    predictions["Lasso Regression (L1)"] = lasso_pred
    metrics_rows.append({"Model": "Lasso Regression (L1)", **evaluate_regression(data.y_test_reg, lasso_pred)})

    # 6. Artificial Neural Network (MLPRegressor - ReLU Activation)
    # Train on MinMax-scaled target (matching DataFlair's MinMaxScaler workflow) and inverse-transform
    y_train_scaled = data.target_scaler.transform(data.y_train_reg.reshape(-1, 1)).ravel()

    ann_relu = MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        max_iter=1000,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
    )
    ann_relu.fit(data.X_train_norm, y_train_scaled)
    ann_relu_pred = data.target_scaler.inverse_transform(
        ann_relu.predict(data.X_test_norm).reshape(-1, 1)
    ).ravel()
    models["ANN (MLP - ReLU)"] = ann_relu
    predictions["ANN (MLP - ReLU)"] = ann_relu_pred
    metrics_rows.append({"Model": "ANN (MLP - ReLU)", **evaluate_regression(data.y_test_reg, ann_relu_pred)})

    # 7. Artificial Neural Network (MLPRegressor - Tanh Activation)
    ann_tanh = MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="tanh",
        solver="adam",
        max_iter=1000,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
    )
    ann_tanh.fit(data.X_train_norm, y_train_scaled)
    ann_tanh_pred = data.target_scaler.inverse_transform(
        ann_tanh.predict(data.X_test_norm).reshape(-1, 1)
    ).ravel()
    models["ANN (MLP - Tanh)"] = ann_tanh
    predictions["ANN (MLP - Tanh)"] = ann_tanh_pred
    metrics_rows.append({"Model": "ANN (MLP - Tanh)", **evaluate_regression(data.y_test_reg, ann_tanh_pred)})

    metrics_df = pd.DataFrame(metrics_rows).sort_values("RMSE").reset_index(drop=True)
    return models, predictions, metrics_df


def train_classification_models(
    data: PreparedDataset,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Train all UML501 Classification models for next-day price direction (Up=1, Down=0).
    """
    classifiers: Dict[str, Any] = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree (Entropy / Info Gain)": DecisionTreeClassifier(
            criterion="entropy", max_depth=5, random_state=42
        ),
        "Decision Tree (Gini Index)": DecisionTreeClassifier(
            criterion="gini", max_depth=5, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=6, random_state=42
        ),
        "Naive Bayes": GaussianNB(),
        "K-Nearest Neighbours (K-NN)": KNeighborsClassifier(n_neighbors=7),
        "Support Vector Machine (SVM)": SVC(kernel="rbf", C=1.0, random_state=42),
    }

    rows = []
    for name, clf in classifiers.items():
        clf.fit(data.X_train_std, data.y_train_cls)
        preds = clf.predict(data.X_test_std)
        rows.append({"Model": name, **evaluate_classification(data.y_test_cls, preds)})

    metrics_df = pd.DataFrame(rows).sort_values("Accuracy", ascending=False).reset_index(drop=True)
    return classifiers, metrics_df


def run_clustering_models(data: PreparedDataset) -> pd.DataFrame:
    """
    Run UML501 Clustering algorithms on standardized stock features:
    - Partitioned method: K-Means (k=3)
    - Hierarchical method: Agglomerative Clustering (k=3)
    - Density-based method: DBSCAN
    """
    X_all_std = np.vstack([data.X_train_std, data.X_test_std])

    kmeans_labels = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(X_all_std)
    hier_labels = AgglomerativeClustering(n_clusters=3).fit_predict(X_all_std)
    dbscan_labels = DBSCAN(eps=2.2, min_samples=10).fit_predict(X_all_std)

    cluster_df = pd.DataFrame(
        {
            "Date": data.feature_df["Date"],
            "Close": data.feature_df["Close"],
            "Volatility_5": data.feature_df["Volatility_5"],
            "PCA_1": data.pca_2d[:, 0],
            "PCA_2": data.pca_2d[:, 1],
            "KMeans_Cluster": kmeans_labels.astype(str),
            "Hierarchical_Cluster": hier_labels.astype(str),
            "DBSCAN_Cluster": dbscan_labels.astype(str),
        }
    )
    return cluster_df


def run_apriori_market_rules(
    data: PreparedDataset,
    min_support: float = 0.08,
    min_confidence: float = 0.50,
) -> pd.DataFrame:
    """
    UML501 Association Rules Learning (Apriori Algorithm):
    Discretizes daily stock indicators into market transactions and mines
    frequent itemsets & association rules (Support, Confidence, Lift)
    predicting Next_Up / Next_Down.
    """
    from itertools import combinations

    df = data.feature_df.copy()
    vol_med = df["Volatility_5"].median()
    vlm_med = df["Volume_lag1"].median()

    transactions = []
    for _, row in df.iterrows():
        items = set()
        items.add("Prev_Up" if row["Daily_Return_lag1"] > 0 else "Prev_Down")
        items.add("Above_MA5" if row["Close_lag1"] >= row["MA_5"] else "Below_MA5")
        items.add("Above_MA10" if row["Close_lag1"] >= row["MA_10"] else "Below_MA10")
        items.add("High_Volatility" if row["Volatility_5"] >= vol_med else "Low_Volatility")
        items.add("High_Volume" if row["Volume_lag1"] >= vlm_med else "Normal_Volume")
        items.add("Next_Up" if row["Direction"] == 1 else "Next_Down")
        transactions.append(frozenset(items))

    n_tx = len(transactions)

    def get_support(itemset: frozenset) -> float:
        return sum(1 for t in transactions if itemset.issubset(t)) / n_tx

    # Level 1 frequent itemsets
    all_items = sorted({item for t in transactions for item in t})
    freq_sets: Dict[frozenset, float] = {}
    current_l = []
    for item in all_items:
        fs = frozenset([item])
        sup = get_support(fs)
        if sup >= min_support:
            freq_sets[fs] = sup
            current_l.append(fs)

    # Apriori candidate generation (k = 2, 3)
    k = 2
    while current_l and k <= 3:
        candidates = set()
        for a, b in combinations(current_l, 2):
            union = a | b
            if len(union) == k:
                # Prune step: all (k-1)-subsets must be frequent
                if all(frozenset(sub) in freq_sets for sub in combinations(union, k - 1)):
                    candidates.add(union)
        next_l = []
        for cand in candidates:
            sup = get_support(cand)
            if sup >= min_support:
                freq_sets[cand] = sup
                next_l.append(cand)
        current_l = next_l
        k += 1

    # Extract rules whose consequent is Next_Up or Next_Down
    rules = []
    targets = {frozenset(["Next_Up"]), frozenset(["Next_Down"])}
    for itemset, sup_ab in freq_sets.items():
        if len(itemset) < 2:
            continue
        for target in targets:
            if target.issubset(itemset):
                antecedent = itemset - target
                sup_a = freq_sets.get(antecedent, get_support(antecedent))
                sup_b = freq_sets.get(target, get_support(target))
                if sup_a == 0 or sup_b == 0:
                    continue
                conf = sup_ab / sup_a
                lift = conf / sup_b
                if conf >= min_confidence:
                    rules.append(
                        {
                            "Antecedent (If)": ", ".join(sorted(antecedent)),
                            "Consequent (Then)": next(iter(target)),
                            "Support": round(sup_ab, 4),
                            "Confidence": round(conf, 4),
                            "Lift": round(lift, 4),
                        }
                    )

    if not rules:
        return pd.DataFrame(columns=["Antecedent (If)", "Consequent (Then)", "Support", "Confidence", "Lift"])

    return pd.DataFrame(rules).sort_values(["Lift", "Confidence"], ascending=False).head(15).reset_index(drop=True)


def predict_next_day(
    data: PreparedDataset,
    reg_models: Dict[str, Any],
    cls_models: Dict[str, Any],
    reg_model_name: str,
    cls_model_name: str,
    close_t1: float,
    open_t1: float,
    high_t1: float,
    low_t1: float,
    volume_t1: float,
) -> Dict[str, Any]:
    """
    Live next-day inference using the latest historical window combined with
    user-adjusted day (t-1) OHLCV inputs.
    """
    last_row = data.feature_df.iloc[-1]
    close_lag2 = float(last_row["Close_lag1"])
    close_lag3 = float(last_row["Close_lag2"])
    close_lag5 = float(last_row["Close_lag3"])

    recent_5 = [close_t1, close_lag2, close_lag3, float(last_row["Close_lag3"]), close_lag5]
    ma_5 = float(np.mean(recent_5))
    ma_10 = float(0.5 * ma_5 + 0.5 * float(last_row["MA_10"]))
    vol_5 = float(np.std(recent_5, ddof=1))
    ret_1 = (close_t1 - close_lag2) / close_lag2 if close_lag2 > 0 else 0.0
    hl_spread = (high_t1 - low_t1) / close_t1 if close_t1 > 0 else 0.0

    x_raw = np.array(
        [[
            close_t1,
            close_lag2,
            close_lag3,
            close_lag5,
            open_t1,
            high_t1,
            low_t1,
            volume_t1,
            ma_5,
            ma_10,
            vol_5,
            ret_1,
            hl_spread,
        ]],
        dtype=np.float64,
    )

    x_std = data.std_scaler.transform(x_raw)
    x_norm = data.minmax_scaler.transform(x_raw)

    reg_model = reg_models[reg_model_name]
    if reg_model_name == "Simple Linear Regression":
        pred_price = float(reg_model.predict(x_std[:, [0]])[0])
    elif reg_model_name.startswith("ANN"):
        pred_scaled = reg_model.predict(x_norm).reshape(-1, 1)
        pred_price = float(data.target_scaler.inverse_transform(pred_scaled)[0, 0])
    else:
        pred_price = float(reg_model.predict(x_std)[0])

    cls_model = cls_models[cls_model_name]
    pred_dir = int(cls_model.predict(x_std)[0])
    pct_change = ((pred_price - close_t1) / close_t1) * 100.0 if close_t1 > 0 else 0.0

    return {
        "predicted_close": round(pred_price, 2),
        "pct_change": round(pct_change, 2),
        "direction": "UP" if pred_dir == 1 else "DOWN",
    }
