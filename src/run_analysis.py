"""
Predictive Maintenance Time Series Analysis
==========================================

This script builds a practical Remaining Useful Life (RUL) prediction workflow
using NASA's C-MAPSS turbofan engine degradation dataset (FD001 subset).

The workflow is intentionally lightweight and portfolio-friendly. It focuses on:
- preparing multivariate engine sensor data
- engineering simple time-aware features
- training a baseline Random Forest regression model
- evaluating model performance on held-out test trajectories
- generating visual outputs that support maintenance planning discussions

The goal is not to produce the most optimized predictive maintenance model.
Instead, the goal is to demonstrate a clear, reproducible analytics workflow
that connects time-series sensor data to reliability-oriented business insight.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Project paths
# -------------
# BASE_DIR points to the project root so outputs can be written in a predictable location.
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
IMAGES_DIR = BASE_DIR / "images"

TRAIN_FILE = DATA_DIR / "train_FD001.txt"
TEST_FILE = DATA_DIR / "test_FD001.txt"
RUL_FILE = DATA_DIR / "RUL_FD001.txt"

# Raw C-MAPSS column layout:
# engine identifier, cycle number, three operating settings, then 21 sensors.
COLUMNS: List[str] = [
    "engine_id",
    "cycle",
    "op_setting_1",
    "op_setting_2",
    "op_setting_3",
] + [f"sensor_{i}" for i in range(1, 22)]

# A compact set of sensors commonly used in quick C-MAPSS baselines.
# This keeps the project focused while avoiding obviously uninformative columns.
SELECTED_SENSORS = [
    "sensor_2",
    "sensor_3",
    "sensor_4",
    "sensor_7",
    "sensor_8",
    "sensor_9",
    "sensor_11",
    "sensor_12",
    "sensor_13",
    "sensor_15",
    "sensor_17",
    "sensor_20",
    "sensor_21",
]


def ensure_directories() -> None:
    """Create output directories if they do not already exist."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)


def load_nasa_file(path: Path) -> pd.DataFrame:
    """
    Load one NASA C-MAPSS text file into a DataFrame.

    The raw files are whitespace-delimited and may include trailing blank columns,
    so this function trims any extras and assigns clean column names.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Missing file: {path.name}. Place the NASA FD001 files inside the data/ folder."
        )

    df = pd.read_csv(path, sep=r"\s+", header=None)

    # Some raw files include empty trailing columns; keep only the expected fields.
    if df.shape[1] > len(COLUMNS):
        df = df.iloc[:, : len(COLUMNS)]

    df.columns = COLUMNS
    return df


def load_rul_file(path: Path) -> pd.Series:
    """
    Load the test-set RUL target file.

    The RUL file contains one value per engine in the test set, representing
    the additional cycles remaining after the final observed test cycle.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Missing file: {path.name}. Place the NASA FD001 files inside the data/ folder."
        )

    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.dropna(axis=1, how="all")
    return df.iloc[:, 0]


def add_training_rul(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Remaining Useful Life for each row in the training set.

    For the training data, the failure point is known, so RUL is simply:
    max cycle for the engine - current cycle.
    """
    max_cycle = df.groupby("engine_id")["cycle"].transform("max")
    output = df.copy()
    output["RUL"] = max_cycle - output["cycle"]
    return output


def add_test_rul(test_df: pd.DataFrame, rul_targets: pd.Series) -> pd.DataFrame:
    """
    Reconstruct row-level RUL values for the test set.

    NASA provides one RUL value per test engine, measured from the last observed
    cycle in the test file. This function converts that into a row-level target
    so the model can be evaluated across the full test trajectories.
    """
    output = test_df.copy()

    max_cycles = output.groupby("engine_id")["cycle"].max().reset_index()
    max_cycles.columns = ["engine_id", "max_cycle_seen"]
    max_cycles["extra_rul"] = rul_targets.values
    max_cycles["true_failure_cycle"] = (
        max_cycles["max_cycle_seen"] + max_cycles["extra_rul"]
    )

    output = output.merge(max_cycles, on="engine_id", how="left")
    output["RUL"] = output["true_failure_cycle"] - output["cycle"]
    return output


def engineer_features(df: pd.DataFrame, sensors: Iterable[str]) -> pd.DataFrame:
    """
    Build simple time-aware features for each engine trajectory.

    For each selected sensor, this function creates:
    - a 5-cycle rolling average
    - a 1-cycle lag
    - a first difference relative to the lag value

    These features help capture gradual degradation patterns over time.
    """
    output = df.copy().sort_values(["engine_id", "cycle"])

    for sensor in sensors:
        output[f"{sensor}_roll5"] = (
            output.groupby("engine_id")[sensor]
            .transform(lambda series: series.rolling(window=5, min_periods=1).mean())
        )
        output[f"{sensor}_lag1"] = output.groupby("engine_id")[sensor].shift(1)
        output[f"{sensor}_delta1"] = output[sensor] - output[f"{sensor}_lag1"]

    # Backfill handles the first lag value within each trajectory; remaining
    # nulls are set to zero so the model receives a fully numeric feature matrix.
    output = output.bfill().fillna(0)
    return output


def build_feature_list(sensors: Iterable[str]) -> List[str]:
    """Return the final feature set used for model training and scoring."""
    features = ["cycle", "op_setting_1", "op_setting_2", "op_setting_3"]
    for sensor in sensors:
        features.extend(
            [
                sensor,
                f"{sensor}_roll5",
                f"{sensor}_lag1",
                f"{sensor}_delta1",
            ]
        )
    return features


def save_plot_engine_lifecycle(train_df: pd.DataFrame) -> None:
    """Plot the distribution of observed engine lifetimes in the training set."""
    max_cycles = train_df.groupby("engine_id")["cycle"].max()

    plt.figure(figsize=(10, 6))
    plt.hist(max_cycles, bins=20)
    plt.title("Engine Lifecycle Distribution (Training Set)")
    plt.xlabel("Cycles Until Failure")
    plt.ylabel("Number of Engines")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "engine_lifecycle_distribution.png", dpi=300)
    plt.close()


def save_plot_sensor_trend(train_df: pd.DataFrame) -> None:
    """
    Visualize a representative sensor trend across a small sample of engines.

    This helps show how degradation patterns evolve over time and gives the
    project a more interpretable operational narrative.
    """
    sample_engines = [1, 2, 3, 4, 5]
    sensor = "sensor_11"

    plt.figure(figsize=(10, 6))
    for engine_id in sample_engines:
        subset = train_df[train_df["engine_id"] == engine_id]
        plt.plot(subset["cycle"], subset[sensor], label=f"Engine {engine_id}")

    plt.title(f"{sensor} Trend Across Engine Cycles")
    plt.xlabel("Cycle")
    plt.ylabel(sensor)
    plt.legend()
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "sensor_trend.png", dpi=300)
    plt.close()


def save_plot_rul_distribution(train_df: pd.DataFrame) -> None:
    """Plot the distribution of Remaining Useful Life values in the training set."""
    plt.figure(figsize=(10, 6))
    plt.hist(train_df["RUL"], bins=30)
    plt.title("Remaining Useful Life Distribution")
    plt.xlabel("RUL")
    plt.ylabel("Observations")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "rul_distribution.png", dpi=300)
    plt.close()


def save_plot_predicted_vs_actual(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    """Compare model predictions against observed RUL values."""
    plt.figure(figsize=(8, 8))
    plt.scatter(y_true, y_pred, alpha=0.6)

    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val])

    plt.title("Predicted vs Actual RUL")
    plt.xlabel("Actual RUL")
    plt.ylabel("Predicted RUL")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "predicted_vs_actual_rul.png", dpi=300)
    plt.close()


def save_plot_error_distribution(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    """Show the distribution of model error to highlight over- and under-prediction."""
    errors = y_true - y_pred

    plt.figure(figsize=(10, 6))
    plt.hist(errors, bins=30)
    plt.title("Prediction Error Distribution")
    plt.xlabel("Actual - Predicted")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "prediction_error_distribution.png", dpi=300)
    plt.close()


def save_plot_survival_curve(train_df: pd.DataFrame) -> None:
    """
    Create a simple survival-style curve using observed failure cycles.

    This is not a formal Weibull model. It is a lightweight visualization that
    helps frame the project in a reliability analytics context.
    """
    failure_cycles = train_df.groupby("engine_id")["cycle"].max().sort_values().to_numpy()
    survival_probability = 1.0 - (
        np.arange(1, len(failure_cycles) + 1) / len(failure_cycles)
    )

    plt.figure(figsize=(10, 6))
    plt.step(failure_cycles, survival_probability, where="post")
    plt.title("Simple Survival-Style Curve Based on Failure Cycles")
    plt.xlabel("Cycle")
    plt.ylabel("Estimated Survival Probability")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "survival_curve.png", dpi=300)
    plt.close()


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    """
    Calculate core regression metrics and save them for quick portfolio review.
    """
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))

    metrics = pd.DataFrame(
        {
            "metric": ["RMSE", "MAE", "R2"],
            "value": [rmse, mae, r2],
        }
    )
    metrics.to_csv(BASE_DIR / "model_metrics.csv", index=False)
    return metrics


def main() -> None:
    """Run the end-to-end predictive maintenance workflow."""
    ensure_directories()

    print("Loading NASA FD001 data...")
    train_df = load_nasa_file(TRAIN_FILE)
    test_df = load_nasa_file(TEST_FILE)
    rul_targets = load_rul_file(RUL_FILE)

    # Add row-level Remaining Useful Life targets to both train and test data.
    train_df = add_training_rul(train_df)
    test_df = add_test_rul(test_df, rul_targets)

    print("Engineering features...")
    train_fe = engineer_features(train_df, SELECTED_SENSORS)
    test_fe = engineer_features(test_df, SELECTED_SENSORS)
    features = build_feature_list(SELECTED_SENSORS)

    X_train = train_fe[features]
    y_train = train_fe["RUL"]
    X_test = test_fe[features]
    y_test = test_fe["RUL"]

    print("Training baseline model...")
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("Saving evaluation metrics and plots...")
    metrics = evaluate_model(y_test.to_numpy(), y_pred)

    # Save feature importance so the repo also shows which variables the
    # baseline model relied on most strongly.
    feature_importance = pd.DataFrame(
        {"feature": features, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False)
    feature_importance.to_csv(BASE_DIR / "feature_importance.csv", index=False)

    save_plot_engine_lifecycle(train_df)
    save_plot_sensor_trend(train_df)
    save_plot_rul_distribution(train_df)
    save_plot_predicted_vs_actual(y_test.to_numpy(), y_pred)
    save_plot_error_distribution(y_test.to_numpy(), y_pred)
    save_plot_survival_curve(train_df)

    print("Done. Top metrics:")
    print(metrics.to_string(index=False))
    print("Outputs written to project root and images/ directory.")


if __name__ == "__main__":
    main()