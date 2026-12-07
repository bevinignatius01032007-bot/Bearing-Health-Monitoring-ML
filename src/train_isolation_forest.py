from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest


PROJECT_DIR = Path(__file__).resolve().parents[1]

FEATURE_PATH = (
    PROJECT_DIR / "data" / "processed"
    / "bearing1_features.csv"
)

BASELINE_PATH = (
    PROJECT_DIR / "results_rerun" / "rms_baseline"
    / "rms_baseline_scores.csv"
)

OUTPUT_DIR = PROJECT_DIR / "results_rerun" / "isolation_forest"
MODEL_DIR = PROJECT_DIR / "results_rerun" /"models"

FEATURES = [
    "rms",
    "peak_to_peak",
    "crest_factor",
    "kurtosis_pearson",
]

QUANTILE = 0.99
PERSISTENCE = 3


def first_persistent_alert(frame, column):
    alerts = frame.loc[
        (frame["split"] == "evaluation")
        & frame[column]
    ]

    if alerts.empty:
        return {
            "recording": None,
            "timestamp": None,
            "elapsed_hours": None,
        }

    row = alerts.iloc[0]

    return {
        "recording": int(row["recording_number"]),
        "timestamp": str(row["timestamp"]),
        "elapsed_hours": float(row["elapsed_hours"]),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    features = pd.read_csv(
        FEATURE_PATH,
        parse_dates=["timestamp"],
    )

    baseline = pd.read_csv(
        BASELINE_PATH,
        parse_dates=["timestamp"],
    )

    required = ["source_file", "timestamp"] + FEATURES

    missing = set(required) - set(features.columns)

    if missing:
        raise ValueError(
            f"Missing feature columns: {sorted(missing)}"
        )

    if (
        features["source_file"].duplicated().any()
        or baseline["source_file"].duplicated().any()
    ):
        raise ValueError("Duplicate source files found.")

    if set(features["source_file"]) != set(
        baseline["source_file"]
    ):
        raise ValueError(
            "Feature and baseline files do not match."
        )

    data = features[required].merge(
        baseline[
            [
                "source_file",
                "split",
                "recording_number",
                "elapsed_hours",
                "persistent_alert",
            ]
        ],
        on="source_file",
        how="inner",
        validate="one_to_one",
    )

    data = data.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    if not np.array_equal(
        data["recording_number"].to_numpy(),
        np.arange(1, 985),
    ):
        raise ValueError(
            "Unexpected recording count or ordering."
        )

    expected_splits = np.array(
        ["reference"] * 200
        + ["calibration"] * 100
        + ["evaluation"] * 684
    )

    if not np.array_equal(
        data["split"].to_numpy(),
        expected_splits,
    ):
        raise ValueError("The saved split has changed.")

    X = data[FEATURES]

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Invalid numerical features.")

    reference = data["split"] == "reference"
    calibration = data["split"] == "calibration"

    model = IsolationForest(
        n_estimators=300,
        max_samples="auto",
        contamination="auto",
        random_state=42,
        n_jobs=-1,
    )

    # Fit only on the reference period.
    model.fit(X.loc[reference])

    # Reverse score direction: larger means more unusual.
    data["anomaly_score"] = -model.score_samples(X)

    threshold = float(
        data.loc[calibration, "anomaly_score"]
        .quantile(QUANTILE)
    )

    # Use our calibration threshold, not model.predict().
    data["ml_exceedance"] = (
        data["anomaly_score"] > threshold
    )

    data["ml_persistent_alert"] = (
        data.groupby("split", sort=False)["ml_exceedance"]
        .transform(
            lambda values: (
                values.astype(int)
                .rolling(
                    PERSISTENCE,
                    min_periods=PERSISTENCE,
                )
                .sum()
                .eq(PERSISTENCE)
            )
        )
        .astype(bool)
    )

    summary = (
        data.groupby("split", sort=False)
        .agg(
            recordings=("anomaly_score", "size"),
            exceedances=("ml_exceedance", "sum"),
            persistent_alert_rows=(
                "ml_persistent_alert", "sum"
            ),
        )
        .reset_index()
    )

    summary["exceedance_percent"] = (
        100 * summary["exceedances"]
        / summary["recordings"]
    )

    rms_alert = first_persistent_alert(
        data,
        "persistent_alert",
    )

    ml_alert = first_persistent_alert(
        data,
        "ml_persistent_alert",
    )

    settings = {
        "features": FEATURES,
        "random_state": 42,
        "n_estimators": 300,
        "threshold_quantile": QUANTILE,
        "score_threshold": threshold,
        "score_direction": "Higher means more unusual",
        "persistence_recordings": PERSISTENCE,
        "first_rms_evaluation_alert": rms_alert,
        "first_ml_evaluation_alert": ml_alert,
    }

    joblib.dump(
        {
            "model": model,
            "features": FEATURES,
            "threshold": threshold,
            "persistence": PERSISTENCE,
        },
        MODEL_DIR / "bearing1_isolation_forest.joblib",
    )

    data.to_csv(
        OUTPUT_DIR / "isolation_forest_scores.csv",
        index=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "isolation_forest_summary.csv",
        index=False,
    )

    with (
        OUTPUT_DIR / "settings.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(settings, file, indent=2)

    fig, axes = plt.subplots(
        2, 1, figsize=(12, 8), sharex=True
    )

    axes[0].plot(
        data["elapsed_hours"],
        data["rms"],
        linewidth=1,
    )
    axes[0].set_ylabel("RMS")
    axes[0].set_title(
        "Bearing 1: RMS and Isolation Forest score"
    )

    axes[1].plot(
        data["elapsed_hours"],
        data["anomaly_score"],
        linewidth=1,
        label="Anomaly score",
    )

    axes[1].axhline(
        threshold,
        color="red",
        linestyle="--",
        label="Calibration threshold",
    )

    axes[1].set_ylabel("Anomaly score")
    axes[1].set_xlabel("Elapsed experiment time (hours)")

    for axis in axes:
        axis.axvline(
            data.iloc[200]["elapsed_hours"],
            color="green",
            linestyle=":",
            label="Calibration starts",
        )
        axis.axvline(
            data.iloc[300]["elapsed_hours"],
            color="orange",
            linestyle=":",
            label="Evaluation starts",
        )
        axis.grid(True)
        axis.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "isolation_forest_trends.png",
        dpi=200,
    )

    print("ISOLATION FOREST COMPLETE")
    print(f"Anomaly-score threshold: {threshold:.6f}")
    print("\nResults by period:")
    print(summary.to_string(index=False))

    print("\nFirst persistent RMS evaluation alert:")
    print(rms_alert)

    print("\nFirst persistent ML evaluation alert:")
    print(ml_alert)

    print(
        "\nThese are anomaly alerts, not confirmed "
        "fault diagnoses or accuracy measurements."
    )

    plt.show()


if __name__ == "__main__":
    main()