"""
DataFlair-style Plotly Dash Web Application (`stock_app.py`)
Modern, responsive fintech dashboard strictly using UML501 ML topics:
- Tab 1: NSE-TATAGLOBAL Forecast & Live Next-Day Simulator
- Tab 2: Multi-Stock Comparison (AAPL, FB, MSFT, TSLA)
- Tab 3: UML501 Analytics (Regression/ANN, Classification, Clustering & Apriori)
"""

from pathlib import Path
import dash
from dash import dcc, html, dash_table
from dash.dependencies import Input, Output
import pandas as pd
import plotly.graph_objs as go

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


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
nse_path, multi_path = ensure_datasets(DATA_DIR)

dataset = prepare_stock_dataset(str(nse_path), train_ratio=0.8)
reg_models, reg_preds, reg_metrics_df = train_regression_and_ann_models(dataset)
cls_models, cls_metrics_df = train_classification_models(dataset)
cluster_df = run_clustering_models(dataset)
rules_df = run_apriori_market_rules(dataset)
two_sigma_res = run_two_sigma_pipeline(DATA_DIR / "marketdata_sample.csv", DATA_DIR / "news_sample.csv")

multi_df = pd.read_csv(multi_path)
multi_df["Date"] = pd.to_datetime(multi_df["Date"])
latest_row = dataset.raw_df.iloc[-1]

app = dash.Dash(__name__, title="Stock Price Prediction — UML501 ML Project")
server = app.server

TABLE_STYLE = {
    "style_table": {"overflowX": "auto", "borderRadius": "8px", "border": "1px solid #e2e8f0"},
    "style_header": {
        "backgroundColor": "#0f172a",
        "color": "#ffffff",
        "fontWeight": "600",
        "fontSize": "13px",
        "padding": "10px 12px",
        "border": "none",
    },
    "style_cell": {
        "padding": "8px 10px",
        "textAlign": "left",
        "fontSize": "12px",
        "whiteSpace": "normal",
        "height": "auto",
        "borderBottom": "1px solid #f1f5f9",
        "borderLeft": "none",
        "borderRight": "none",
    },
    "style_data_conditional": [
        {"if": {"row_index": "odd"}, "backgroundColor": "#f8fafc"}
    ],
}

app.layout = html.Div(
    style={"maxWidth": "1340px", "margin": "0 auto", "padding": "20px 24px 40px 24px"},
    children=[
        # Header Banner
        html.Div(
            style={
                "background": "linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%)",
                "color": "#ffffff",
                "borderRadius": "14px",
                "padding": "22px 28px",
                "marginBottom": "18px",
                "boxShadow": "0 8px 20px rgba(15, 23, 42, 0.14)",
                "display": "flex",
                "justifyContent": "space-between",
                "alignItems": "center",
                "flexWrap": "wrap",
                "gap": "14px",
            },
            children=[
                html.Div(
                    children=[
                        html.H1(
                            "Stock Price Prediction Dashboard",
                            style={"margin": "0 0 4px 0", "fontSize": "24px", "fontWeight": "700"},
                        ),
                        html.P(
                            "DataFlair Project Architecture • Powered strictly by UML501 Machine Learning Topics",
                            style={"margin": "0", "color": "#cbd5e1", "fontSize": "13px"},
                        ),
                    ]
                ),
                html.Div(
                    style={
                        "display": "flex",
                        "gap": "12px",
                        "flexWrap": "wrap",
                        "fontSize": "12px",
                    },
                    children=[
                        html.Div(
                            f"Cleaned Rows: {dataset.cleaning_report['final_rows']} ({dataset.cleaning_report['missing_imputed']} imputed)",
                            style={"backgroundColor": "rgba(255,255,255,0.12)", "padding": "7px 12px", "borderRadius": "8px", "fontWeight": "600"},
                        ),
                        html.Div(
                            f"Split: {len(dataset.dates_train)} Train / {len(dataset.dates_test)} Test",
                            style={"backgroundColor": "rgba(255,255,255,0.12)", "padding": "7px 12px", "borderRadius": "8px", "fontWeight": "600"},
                        ),
                    ],
                ),
            ],
        ),
        # Modern Pill Tabs
        dcc.Tabs(
            id="tabs",
            value="tab-nse",
            parent_className="custom-tabs-container",
            className="custom-tabs",
            children=[
                # TAB 1: NSE-TATAGLOBAL Forecast & Live Simulator
                dcc.Tab(
                    label="NSE-TATAGLOBAL Forecast & Simulator",
                    value="tab-nse",
                    className="custom-tab",
                    selected_className="custom-tab--selected",
                    children=[
                        html.Div(
                            className="two-col-asymmetric",
                            children=[
                                # Left Panel: Live Next-Day Simulator
                                html.Div(
                                    className="panel-card",
                                    children=[
                                        html.Div(
                                            style={"display": "flex", "justifyContent": "space-between", "alignItems": "center", "marginBottom": "14px"},
                                            children=[
                                                html.H3("Next-Day Simulator", style={"margin": "0", "fontSize": "16px", "fontWeight": "700"}),
                                                html.Button("Reset Latest", id="btn-reset-sim", n_clicks=0, className="btn-reset"),
                                            ],
                                        ),
                                        html.Div(
                                            style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "10px", "marginBottom": "12px"},
                                            children=[
                                                html.Div([html.Label("Prev Close (₹)", style={"fontSize": "12px", "fontWeight": "600", "color": "#475569"}), dcc.Input(id="inp-close", type="number", value=round(float(latest_row["Close"]), 2), step=0.5, className="sim-input")]),
                                                html.Div([html.Label("Prev Open (₹)", style={"fontSize": "12px", "fontWeight": "600", "color": "#475569"}), dcc.Input(id="inp-open", type="number", value=round(float(latest_row["Open"]), 2), step=0.5, className="sim-input")]),
                                                html.Div([html.Label("Prev High (₹)", style={"fontSize": "12px", "fontWeight": "600", "color": "#475569"}), dcc.Input(id="inp-high", type="number", value=round(float(latest_row["High"]), 2), step=0.5, className="sim-input")]),
                                                html.Div([html.Label("Prev Low (₹)", style={"fontSize": "12px", "fontWeight": "600", "color": "#475569"}), dcc.Input(id="inp-low", type="number", value=round(float(latest_row["Low"]), 2), step=0.5, className="sim-input")]),
                                            ],
                                        ),
                                        html.Div(
                                            style={"marginBottom": "12px"},
                                            children=[
                                                html.Label("Trade Volume", style={"fontSize": "12px", "fontWeight": "600", "color": "#475569"}),
                                                dcc.Input(id="inp-vol", type="number", value=int(latest_row["Total Trade Quantity"]), step=10000, className="sim-input"),
                                            ],
                                        ),
                                        html.Div(
                                            style={"marginBottom": "16px"},
                                            children=[
                                                html.Label("Direction Classifier", style={"fontSize": "12px", "fontWeight": "600", "color": "#475569", "marginBottom": "4px", "display": "block"}),
                                                dcc.Dropdown(
                                                    id="cls-model-dropdown",
                                                    options=[{"label": m, "value": m} for m in cls_metrics_df["Model"].tolist()],
                                                    value=cls_metrics_df.iloc[0]["Model"],
                                                    clearable=False,
                                                ),
                                            ],
                                        ),
                                        html.Div(id="live-prediction-banner"),
                                    ],
                                ),
                                # Right Panel: Model Selector + KPIs + Validation Chart
                                html.Div(
                                    className="panel-card",
                                    children=[
                                        html.Div(
                                            style={"display": "flex", "justifyContent": "space-between", "alignItems": "center", "flexWrap": "wrap", "gap": "12px", "marginBottom": "16px"},
                                            children=[
                                                html.H3("Validation Forecast (Actual vs Predicted)", style={"margin": "0", "fontSize": "16px", "fontWeight": "700"}),
                                                dcc.Dropdown(
                                                    id="reg-model-dropdown",
                                                    options=[{"label": m, "value": m} for m in reg_metrics_df["Model"].tolist()],
                                                    value=reg_metrics_df.iloc[0]["Model"],
                                                    clearable=False,
                                                    style={"width": "300px"},
                                                ),
                                            ],
                                        ),
                                        html.Div(id="reg-kpi-cards", className="kpi-grid"),
                                        dcc.Graph(id="Predicted Data", config={"displayModeBar": False}, style={"height": "360px"}),
                                    ],
                                ),
                            ],
                        ),
                        # Full-width Historical Timeline
                        html.Div(
                            className="panel-card",
                            children=[
                                html.H3("Historical Closing Price (Train + Validation Split)", style={"margin": "0 0 8px 0", "fontSize": "16px", "fontWeight": "700"}),
                                dcc.Graph(
                                    id="Actual Data",
                                    config={"displayModeBar": False},
                                    style={"height": "340px"},
                                    figure={
                                        "data": [
                                            go.Scatter(x=dataset.dates_train, y=dataset.y_train_reg, mode="lines", name="Train Close (80%)", line={"color": "#2563eb", "width": 2}),
                                            go.Scatter(x=dataset.dates_test, y=dataset.y_test_reg, mode="lines", name="Validation Close (20%)", line={"color": "#16a34a", "width": 2}),
                                        ],
                                        "layout": go.Layout(
                                            margin={"l": 50, "r": 20, "t": 20, "b": 40},
                                            xaxis={"title": "Date"},
                                            yaxis={"title": "Closing Price (INR)"},
                                            hovermode="x unified",
                                            template="plotly_white",
                                            legend={"orientation": "h", "y": 1.08},
                                        ),
                                    },
                                ),
                            ],
                        ),
                    ],
                ),
                # TAB 2: Multi-Stock Comparison (Unified Selector + Side-by-Side Charts)
                dcc.Tab(
                    label="Multi-Stock Comparison (AAPL / FB / MSFT / TSLA)",
                    value="tab-multi",
                    className="custom-tab",
                    selected_className="custom-tab--selected",
                    children=[
                        html.Div(
                            className="panel-card",
                            style={"marginBottom": "20px"},
                            children=[
                                html.Div(
                                    style={"display": "flex", "alignItems": "center", "justifyContent": "space-between", "flexWrap": "wrap", "gap": "12px"},
                                    children=[
                                        html.Div(
                                            [
                                                html.H3("Select Stocks to Compare", style={"margin": "0", "fontSize": "16px", "fontWeight": "700"}),
                                                html.Span("Both High/Low and Volume charts update together", style={"fontSize": "12px", "color": "#64748b"}),
                                            ]
                                        ),
                                        dcc.Dropdown(
                                            id="my-dropdown",
                                            options=[
                                                {"label": "Apple (AAPL)", "value": "AAPL"},
                                                {"label": "Facebook (FB)", "value": "FB"},
                                                {"label": "Microsoft (MSFT)", "value": "MSFT"},
                                                {"label": "Tesla (TSLA)", "value": "TSLA"},
                                            ],
                                            multi=True,
                                            value=["FB", "AAPL"],
                                            style={"minWidth": "340px", "flex": "1", "maxWidth": "520px"},
                                        ),
                                    ],
                                ),
                            ],
                        ),
                        html.Div(
                            className="two-col-equal",
                            children=[
                                html.Div(className="panel-card", children=[dcc.Graph(id="highlow", config={"displayModeBar": False}, style={"height": "420px"})]),
                                html.Div(className="panel-card", children=[dcc.Graph(id="volume", config={"displayModeBar": False}, style={"height": "420px"})]),
                            ],
                        ),
                    ],
                ),
                # TAB 3: UML501 Analytics
                dcc.Tab(
                    label="UML501 Models: Classification, Clustering & Apriori",
                    value="tab-uml501",
                    className="custom-tab",
                    selected_className="custom-tab--selected",
                    children=[
                        html.Div(
                            className="two-col-equal",
                            children=[
                                html.Div(
                                    className="panel-card",
                                    children=[
                                        html.H3("Regression & ANN Error (RMSE)", style={"margin": "0 0 8px 0", "fontSize": "16px", "fontWeight": "700"}),
                                        dcc.Graph(
                                            config={"displayModeBar": False},
                                            style={"height": "320px"},
                                            figure={
                                                "data": [go.Bar(x=reg_metrics_df["RMSE"], y=reg_metrics_df["Model"], orientation="h", marker={"color": "#2563eb"})],
                                                "layout": go.Layout(
                                                    margin={"l": 190, "r": 20, "t": 15, "b": 40},
                                                    xaxis={"title": "RMSE (INR) — Lower is Better"},
                                                    yaxis={"autorange": "reversed"},
                                                    template="plotly_white",
                                                ),
                                            },
                                        ),
                                    ],
                                ),
                                html.Div(
                                    className="panel-card",
                                    children=[
                                        html.H3("Regression & ANN Metrics", style={"margin": "0 0 12px 0", "fontSize": "16px", "fontWeight": "700"}),
                                        dash_table.DataTable(
                                            data=reg_metrics_df.to_dict("records"),
                                            columns=[{"name": c, "id": c} for c in reg_metrics_df.columns],
                                            **TABLE_STYLE,
                                        ),
                                    ],
                                ),
                            ],
                        ),
                        html.Div(
                            className="panel-card",
                            style={"marginBottom": "20px"},
                            children=[
                                html.H3("Classification Models (Next-Day Direction: Up vs Down)", style={"margin": "0 0 12px 0", "fontSize": "16px", "fontWeight": "700"}),
                                dash_table.DataTable(
                                    data=cls_metrics_df.to_dict("records"),
                                    columns=[{"name": c, "id": c} for c in cls_metrics_df.columns],
                                    **TABLE_STYLE,
                                ),
                            ],
                        ),
                        html.Div(
                            className="two-col-equal",
                            children=[
                                html.Div(
                                    className="panel-card",
                                    children=[
                                        html.Div(
                                            style={"display": "flex", "justifyContent": "space-between", "alignItems": "center", "flexWrap": "wrap", "gap": "10px", "marginBottom": "10px"},
                                            children=[
                                                html.H3("Clustering Market Regimes (2D PCA)", style={"margin": "0", "fontSize": "16px", "fontWeight": "700"}),
                                                dcc.Dropdown(
                                                    id="cluster-algo-dropdown",
                                                    options=[
                                                        {"label": "K-Means (Partitioned, k=3)", "value": "KMeans_Cluster"},
                                                        {"label": "Agglomerative (Hierarchical, k=3)", "value": "Hierarchical_Cluster"},
                                                        {"label": "DBSCAN (Density-Based)", "value": "DBSCAN_Cluster"},
                                                    ],
                                                    value="KMeans_Cluster",
                                                    clearable=False,
                                                    style={"width": "250px"},
                                                ),
                                            ],
                                        ),
                                        dcc.Graph(id="cluster-plot", config={"displayModeBar": False}, style={"height": "360px"}),
                                    ],
                                ),
                                html.Div(
                                    className="panel-card",
                                    children=[
                                        html.H3("Association Rules (Apriori Algorithm)", style={"margin": "0 0 4px 0", "fontSize": "16px", "fontWeight": "700"}),
                                        html.P("Frequent indicator rules predicting Next_Up / Next_Down", style={"margin": "0 0 12px 0", "fontSize": "12px", "color": "#64748b"}),
                                        dash_table.DataTable(
                                            data=rules_df.head(8).to_dict("records"),
                                            columns=[{"name": c, "id": c} for c in rules_df.columns],
                                            **TABLE_STYLE,
                                        ),
                                    ],
                                ),
                            ],
                        ),
                    ],
                ),
                # TAB 4: Two Sigma Market + News Integration
                dcc.Tab(
                    label="Two Sigma: Market + News Integration",
                    value="tab-twosigma",
                    className="custom-tab",
                    selected_className="custom-tab--selected",
                    children=[
                        html.Div(
                            className="panel-card",
                            style={"marginBottom": "20px"},
                            children=[
                                html.Div(
                                    style={"display": "flex", "justifyContent": "space-between", "alignItems": "center", "flexWrap": "wrap", "gap": "12px"},
                                    children=[
                                        html.Div(
                                            [
                                                html.H3("Two Sigma Financial News (Market + News Data Integration)", style={"margin": "0", "fontSize": "16px", "fontWeight": "700"}),
                                                html.Span(
                                                    f"Joined {two_sigma_res.integration_report['market_rows']} market rows with "
                                                    f"{two_sigma_res.integration_report['news_rows']} news articles "
                                                    f"({two_sigma_res.integration_report['rows_with_news']} matched asset-days)",
                                                    style={"fontSize": "12px", "color": "#64748b"},
                                                ),
                                            ]
                                        ),
                                        dcc.Dropdown(
                                            id="ts-asset-dropdown",
                                            options=[{"label": "All Assets", "value": "ALL"}]
                                            + [{"label": c, "value": c} for c in sorted(two_sigma_res.merged_df["assetCode"].unique())],
                                            value="ALL",
                                            clearable=False,
                                            style={"width": "220px"},
                                        ),
                                    ],
                                ),
                            ],
                        ),
                        html.Div(
                            className="two-col-equal",
                            children=[
                                html.Div(
                                    className="panel-card",
                                    children=[
                                        html.H3("News Net Sentiment vs 10-Day Future Return", style={"margin": "0 0 8px 0", "fontSize": "16px", "fontWeight": "700"}),
                                        dcc.Graph(id="ts-sentiment-scatter", config={"displayModeBar": False}, style={"height": "340px"}),
                                    ],
                                ),
                                html.Div(
                                    className="panel-card",
                                    children=[
                                        html.H3("Regression & ANN (Predicting returnsOpenNextMktres10)", style={"margin": "0 0 12px 0", "fontSize": "16px", "fontWeight": "700"}),
                                        dash_table.DataTable(
                                            data=two_sigma_res.reg_metrics.to_dict("records"),
                                            columns=[{"name": c, "id": c} for c in two_sigma_res.reg_metrics.columns],
                                            **TABLE_STYLE,
                                        ),
                                    ],
                                ),
                            ],
                        ),
                        html.Div(
                            className="panel-card",
                            children=[
                                html.H3("Classification Models (Predicting Positive vs Negative 10-Day Return)", style={"margin": "0 0 12px 0", "fontSize": "16px", "fontWeight": "700"}),
                                dash_table.DataTable(
                                    data=two_sigma_res.cls_metrics.to_dict("records"),
                                    columns=[{"name": c, "id": c} for c in two_sigma_res.cls_metrics.columns],
                                    **TABLE_STYLE,
                                ),
                            ],
                        ),
                    ],
                ),
            ],
        ),
    ],
)


@app.callback(
    [
        Output("inp-close", "value"),
        Output("inp-open", "value"),
        Output("inp-high", "value"),
        Output("inp-low", "value"),
        Output("inp-vol", "value"),
    ],
    [Input("btn-reset-sim", "n_clicks")],
    prevent_initial_call=True,
)
def reset_simulator(_n_clicks):
    """Reset simulator inputs to the latest historical day."""
    return (
        round(float(latest_row["Close"]), 2),
        round(float(latest_row["Open"]), 2),
        round(float(latest_row["High"]), 2),
        round(float(latest_row["Low"]), 2),
        int(latest_row["Total Trade Quantity"]),
    )


@app.callback(
    Output("live-prediction-banner", "children"),
    [
        Input("reg-model-dropdown", "value"),
        Input("cls-model-dropdown", "value"),
        Input("inp-close", "value"),
        Input("inp-open", "value"),
        Input("inp-high", "value"),
        Input("inp-low", "value"),
        Input("inp-vol", "value"),
    ],
)
def update_live_prediction(reg_name, cls_name, close_v, open_v, high_v, low_v, vol_v):
    """Run live next-day regression & classification inference."""
    if None in (close_v, open_v, high_v, low_v, vol_v):
        return html.Div("Enter valid OHLCV values to predict.", style={"color": "#64748b", "fontSize": "13px"})

    res = predict_next_day(
        dataset,
        reg_models,
        cls_models,
        reg_name,
        cls_name,
        float(close_v),
        float(open_v),
        float(high_v),
        float(low_v),
        float(vol_v),
    )
    is_up = res["direction"] == "UP"
    badge_bg = "#dcfce7" if is_up else "#fee2e2"
    badge_fg = "#166534" if is_up else "#991b1b"

    return html.Div(
        style={
            "backgroundColor": "#f8fafc",
            "border": "1px solid #cbd5e1",
            "borderRadius": "10px",
            "padding": "14px",
        },
        children=[
            html.Div(f"Predicted Next Close ({reg_name})", style={"fontSize": "11px", "fontWeight": "600", "color": "#64748b", "textTransform": "uppercase"}),
            html.Div(
                style={"display": "flex", "alignItems": "baseline", "gap": "8px", "margin": "4px 0 10px 0"},
                children=[
                    html.Span(f"₹{res['predicted_close']:.2f}", style={"fontSize": "26px", "fontWeight": "700", "color": "#0f172a"}),
                    html.Span(f"({res['pct_change']:+.2f}%)", style={"fontSize": "14px", "fontWeight": "700", "color": "#16a34a" if res["pct_change"] >= 0 else "#dc2626"}),
                ],
            ),
            html.Div(
                f"Direction ({cls_name}): {res['direction']}",
                style={"display": "inline-block", "backgroundColor": badge_bg, "color": badge_fg, "padding": "5px 12px", "borderRadius": "999px", "fontWeight": "700", "fontSize": "12px"},
            ),
        ],
    )


@app.callback(
    [Output("Predicted Data", "figure"), Output("reg-kpi-cards", "children")],
    [Input("reg-model-dropdown", "value")],
)
def update_prediction_chart(selected_model: str):
    """Update Tab 1 predicted vs actual chart and UML501 evaluation cards."""
    preds = reg_preds[selected_model]
    row = reg_metrics_df[reg_metrics_df["Model"] == selected_model].iloc[0]

    cards = [
        html.Div([html.Div("RMSE", className="kpi-label"), html.Div(f"{row['RMSE']:.4f}", className="kpi-value")], className="kpi-card"),
        html.Div([html.Div("Mean Abs Error", className="kpi-label"), html.Div(f"{row['MAE']:.4f}", className="kpi-value")], className="kpi-card"),
        html.Div([html.Div("Correlation (r)", className="kpi-label"), html.Div(f"{row['Correlation']:.4f}", className="kpi-value")], className="kpi-card"),
        html.Div([html.Div("R-Square (R²)", className="kpi-label"), html.Div(f"{row['R2']:.4f}", className="kpi-value")], className="kpi-card"),
    ]

    fig = {
        "data": [
            go.Scatter(x=dataset.dates_test, y=dataset.y_test_reg, mode="lines", name="Actual Close", line={"color": "#16a34a", "width": 2.2}),
            go.Scatter(x=dataset.dates_test, y=preds, mode="lines", name=f"Predicted ({selected_model})", line={"color": "#dc2626", "width": 2, "dash": "dash"}),
        ],
        "layout": go.Layout(
            margin={"l": 50, "r": 20, "t": 15, "b": 40},
            xaxis={"title": "Date"},
            yaxis={"title": "Closing Price (INR)"},
            hovermode="x unified",
            template="plotly_white",
            legend={"orientation": "h", "y": 1.1},
        ),
    }
    return fig, cards


@app.callback([Output("highlow", "figure"), Output("volume", "figure")], [Input("my-dropdown", "value")])
def update_multi_stock(selected_dropdown):
    """Update Tab 2 High vs Low and Market Volume charts together."""
    dropdown = {"TSLA": "Tesla", "AAPL": "Apple", "FB": "Facebook", "MSFT": "Microsoft"}
    selected = selected_dropdown or ["FB"]
    hl_traces = []
    vol_traces = []

    for stock in selected:
        sub = multi_df[multi_df["Stock"] == stock]
        hl_traces.append(go.Scatter(x=sub["Date"], y=sub["High"], mode="lines", opacity=0.85, name=f"High {dropdown[stock]}"))
        hl_traces.append(go.Scatter(x=sub["Date"], y=sub["Low"], mode="lines", opacity=0.6, name=f"Low {dropdown[stock]}"))
        vol_traces.append(go.Scatter(x=sub["Date"], y=sub["Volume"], mode="lines", opacity=0.8, name=f"Volume {dropdown[stock]}"))

    label_str = ", ".join(dropdown[s] for s in selected)
    hl_fig = {
        "data": hl_traces,
        "layout": go.Layout(
            title=f"High vs Low Prices ({label_str})",
            margin={"l": 50, "r": 20, "t": 45, "b": 40},
            xaxis={"title": "Date"},
            yaxis={"title": "Price (USD)"},
            hovermode="x unified",
            template="plotly_white",
        ),
    }
    vol_fig = {
        "data": vol_traces,
        "layout": go.Layout(
            title=f"Market Volume ({label_str})",
            margin={"l": 55, "r": 20, "t": 45, "b": 40},
            xaxis={"title": "Date"},
            yaxis={"title": "Volume"},
            hovermode="x unified",
            template="plotly_white",
        ),
    }
    return hl_fig, vol_fig


@app.callback(Output("cluster-plot", "figure"), [Input("cluster-algo-dropdown", "value")])
def update_cluster_plot(cluster_col: str):
    """Update Tab 3 PCA cluster scatter plot."""
    traces = []
    for label in sorted(cluster_df[cluster_col].unique()):
        sub = cluster_df[cluster_df[cluster_col] == label]
        traces.append(
            go.Scatter(
                x=sub["PCA_1"],
                y=sub["PCA_2"],
                mode="markers",
                name=f"Cluster {label}",
                marker={"size": 7, "opacity": 0.78},
                text=[f"Date: {d.strftime('%Y-%m-%d')}<br>Close: ₹{c:.2f}" for d, c in zip(sub["Date"], sub["Close"])],
            )
        )
    return {
        "data": traces,
        "layout": go.Layout(
            margin={"l": 45, "r": 20, "t": 20, "b": 40},
            xaxis={"title": "PCA Component 1"},
            yaxis={"title": "PCA Component 2"},
            template="plotly_white",
            legend={"orientation": "h", "y": 1.1},
        ),
    }


@app.callback(Output("ts-sentiment-scatter", "figure"), [Input("ts-asset-dropdown", "value")])
def update_two_sigma_scatter(asset_code: str):
    """Update Two Sigma News Net Sentiment vs 10-Day Future Return scatter plot."""
    df = two_sigma_res.merged_df
    if asset_code and asset_code != "ALL":
        df = df[df["assetCode"] == asset_code]
    df = df[df["news_count"] > 0]

    traces = []
    for direction, label, color in [(1, "Positive 10D Return", "#16a34a"), (0, "Negative 10D Return", "#dc2626")]:
        sub = df[df["target_dir"] == direction]
        traces.append(
            go.Scatter(
                x=sub["net_sentiment"],
                y=sub["returnsOpenNextMktres10"],
                mode="markers",
                name=label,
                marker={"size": 6, "opacity": 0.65, "color": color},
                text=[f"{a} ({d.strftime('%Y-%m-%d')})" for a, d in zip(sub["assetCode"], sub["date"])],
            )
        )
    return {
        "data": traces,
        "layout": go.Layout(
            margin={"l": 55, "r": 20, "t": 15, "b": 40},
            xaxis={"title": "Net News Sentiment (Pos - Neg)"},
            yaxis={"title": "10D Future Return"},
            template="plotly_white",
            legend={"orientation": "h", "y": 1.1},
        ),
    }


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)
