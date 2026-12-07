from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parents[1]

FEATURE_PATH = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "bearing1_features.csv"
)

RESULTS_DIR = PROJECT_DIR / "results_rerun" / "rms_baseline"

REFERENCE_COUNT = 200
CALIBRATION_COUNT = 100

THRESHOLD_QUANTILE = 0.99
PERSISTENCE_RECORDINGS = 3


def first_alert_text(frame):
    alerts = frame.loc[frame["persistent_alert"]]

    if alerts.empty:
        return "None within the later evaluation period"

    first = alerts.iloc[0]

    return (
        f"{first['timestamp']} "
        f"(recording {int(first['recording_number'])}, "
        f"elapsed {first['elapsed_hours']:.3f} hours)"
    )


def main():
    if not FEATURE_PATH.exists():
        raise FileNotFoundError(
            "bearing1_features.csv was not found. "
            "Run src/extract_features.py first."
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(
        FEATURE_PATH,
        parse_dates=["timestamp"],
    )

    required_columns = {
        "timestamp",
        "source_file",
        "rms",
    }

    missing = required_columns - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    data = (
        data.sort_values("timestamp")
        .reset_index(drop=True)
    )

    if data["timestamp"].isna().any():
        raise ValueError("Invalid recording timestamps.")

    if data["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps were found.")

    if not np.isfinite(data["rms"].to_numpy()).all():
        raise ValueError("RMS contains invalid values.")

    if (data["rms"] <= 0).any():
        raise ValueError("RMS must be positive for this analysis.")

    evaluation_start = REFERENCE_COUNT + CALIBRATION_COUNT

    if len(data) <= evaluation_start:
        raise ValueError(
            "Not enough rows for the proposed split."
        )

    if len(data) != 984:
        raise ValueError(
            f"Expected 984 recordings, found {len(data)}. "
            "Check the extraction before continuing."
        )

    data["recording_number"] = np.arange(1, len(data) + 1)

    data["elapsed_hours"] = (
        data["timestamp"] - data["timestamp"].iloc[0]
    ).dt.total_seconds() / 3600.0

    data["split"] = "evaluation"
    data.loc[
        :REFERENCE_COUNT - 1,
        "split",
    ] = "reference"

    data.loc[
        REFERENCE_COUNT:evaluation_start - 1,
        "split",
    ] = "calibration"

    calibration = data.iloc[
        REFERENCE_COUNT:evaluation_start
    ]

    threshold = float(
        calibration["rms"].quantile(THRESHOLD_QUANTILE)
    )

    data["rms_exceedance"] = data["rms"] > threshold

    # Persistence is evaluated separately within each split.
    # Three consecutive exceedances are required.
    data["persistent_alert"] = (
        data.groupby("split", sort=False)["rms_exceedance"]
        .transform(
            lambda values: (
                values.astype(int)
                .rolling(
                    PERSISTENCE_RECORDINGS,
                    min_periods=PERSISTENCE_RECORDINGS,
                )
                .sum()
                .eq(PERSISTENCE_RECORDINGS)
            )
        )
        .astype(bool)
    )

    summary = (
        data.groupby("split", sort=False)
        .agg(
            recordings=("rms", "size"),
            rms_exceedances=("rms_exceedance", "sum"),
            persistent_alert_rows=("persistent_alert", "sum"),
        )
        .reset_index()
    )

    summary["exceedance_percent"] = (
        100.0
        * summary["rms_exceedances"]
        / summary["recordings"]
    )

    evaluation = data.loc[
        data["split"] == "evaluation"
    ]

    first_alert = first_alert_text(evaluation)

    data.to_csv(
        RESULTS_DIR / "rms_baseline_scores.csv",
        index=False,
    )

    summary.to_csv(
        RESULTS_DIR / "rms_baseline_summary.csv",
        index=False,
    )

    data[
        [
            "recording_number",
            "timestamp",
            "source_file",
            "split",
        ]
    ].to_csv(
        RESULTS_DIR / "split_manifest.csv",
        index=False,
    )

    settings = {
        "feature": "rms",
        "reference_recordings": REFERENCE_COUNT,
        "calibration_recordings": CALIBRATION_COUNT,
        "evaluation_recordings": int(len(evaluation)),
        "threshold_quantile": THRESHOLD_QUANTILE,
        "threshold": threshold,
        "persistence_recordings": PERSISTENCE_RECORDINGS,
        "first_evaluation_persistent_alert": first_alert,
        "interpretation": (
            "Exceedances are not confirmed fault labels. "
            "Early reference and calibration periods are "
            "assumed, not certified, healthy."
        ),
    }

    with (
        RESULTS_DIR / "rms_baseline_settings.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(settings, file, indent=2)

    fig, axis = plt.subplots(figsize=(12, 6))

    axis.plot(
        data["elapsed_hours"],
        data["rms"],
        linewidth=1.0,
        label="Bearing 1 RMS",
    )

    axis.axhline(
        threshold,
        color="red",
        linestyle="--",
        label="Calibration 99th-percentile threshold",
    )

    reference_end = data.iloc[
        REFERENCE_COUNT
    ]["elapsed_hours"]

    calibration_end = data.iloc[
        evaluation_start
    ]["elapsed_hours"]

    axis.axvspan(
        0,
        reference_end,
        color="green",
        alpha=0.10,
        label="Reference period",
    )

    axis.axvspan(
        reference_end,
        calibration_end,
        color="orange",
        alpha=0.15,
        label="Calibration period",
    )

    evaluation_alerts = evaluation.loc[
        evaluation["persistent_alert"]
    ]

    axis.scatter(
        evaluation_alerts["elapsed_hours"],
        evaluation_alerts["rms"],
        color="red",
        s=14,
        label="Persistent evaluation alert",
        zorder=3,
    )

    axis.set_title(
        "RMS baseline: fixed threshold and chronological split"
    )
    axis.set_xlabel("Elapsed experiment time (hours)")
    axis.set_ylabel("RMS of recorded amplitude")
    axis.grid(True)
    axis.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(
        RESULTS_DIR / "rms_baseline.png",
        dpi=200,
    )

    print("RMS BASELINE COMPLETE")
    print(f"Total recordings: {len(data)}")
    print(f"Reference recordings: {REFERENCE_COUNT}")
    print(f"Calibration recordings: {CALIBRATION_COUNT}")
    print(f"Evaluation recordings: {len(evaluation)}")
    print(f"RMS threshold: {threshold:.6f}")

    print("\nResults by period:")
    print(summary.to_string(index=False))

    print("\nFirst persistent evaluation alert:")
    print(first_alert)

    print(
        "\nPersistent-alert rows are not separate "
        "alert episodes."
    )
    print(
        "Exceedance percentages are not classification "
        "accuracy or verified false-alarm rates."
    )
    print(f"\nSaved results in: {RESULTS_DIR}")

    plt.show()


if __name__ == "__main__":
    main()