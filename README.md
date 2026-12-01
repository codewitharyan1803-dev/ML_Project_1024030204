# Stock Price Prediction — Machine Learning Project (UML501 Edition)

This project recreates the **DataFlair Stock Price Prediction** tutorial (`NSE-TATAGLOBAL` + multi-stock Plotly Dash dashboard) using **strictly the topics from the UML501: Machine Learning syllabus** (no LSTM/RNN/Transformers).

## UML501 Syllabus Mapping

| UML501 Unit | Implemented In | Techniques Used |
|---|---|---|
| **Data Pre-processing** | [preprocessing.py](src/preprocessing.py) | Data Cleaning (missing value imputation, deduplication, chronological sort), Data Integration & Transformation (lagged OHLCV, 5/10-day moving averages, volatility, returns), Data Reduction (2D PCA), Feature Scaling (Normalization via `MinMaxScaler` & Standardization via `StandardScaler`), Chronological 80/20 Train/Test Split |
| **Regression** | [models.py](src/models.py) | Simple Linear Regression, Multiple Linear Regression, Polynomial Regression (Degree 2), Regularization (Ridge L2 & Lasso L1); evaluated with **RMSE, MAE, Correlation (r), and R-Square ($R^2$)** |
| **Artificial Neural Network** | [models.py](src/models.py) | Feed-forward Multi-Layer Perceptron (`MLPRegressor`) with **ReLU** and **Tanh** activation functions |
| **Classification** | [models.py](src/models.py) | Next-day price direction (Up/Down) using Logistic Regression, Decision Tree (Information Gain / Entropy & Gini Index), Random Forest, Naive Bayes, K-NN, and SVM; evaluated with **Accuracy, Sensitivity (Recall), Specificity, Precision, F1** |
| **Clustering** | [models.py](src/models.py) | Market regime discovery using Partitioned (`K-Means`), Hierarchical (`AgglomerativeClustering`), and Density-based (`DBSCAN`) clustering |
| **Association Rules Learning** | [models.py](src/models.py) | **Apriori Algorithm** mining frequent market-indicator rules (`Support`, `Confidence`, `Lift`) for `Next_Up` / `Next_Down` |

## Quickstart

```bash
cd stock-price-prediction
pip install -r requirements.txt

# 1. Run training, evaluation, and generate artifacts
python train.py

# 2. Launch the DataFlair-style Plotly Dash dashboard
python stock_app.py
```

Open `http://127.0.0.1:8050` in your browser.
