from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parents[1]

BASELINE_DIR = (
    PROJECT_DIR / "results" / "rms_baseline"
)

ML_DIR = (
    PROJECT_DIR / "results" / "isolation_forest"
)

OUTPUT_DIR = (
    PROJECT_DIR / "results" / "alert_comparison"
)


def read_boolean(series):
    text = series.astype(str).str.lower()

    if not text.isin(["true", "false"]).all():
        raise ValueError(
            f"Invalid Boolean values in {series.name}."
        )

    return text.eq("true")


def first_alert(frame, column):
    alerts = frame.loc[
        (frame["split"] == "evaluation")
        & frame[column]
    ]

    if alerts.empty:
        return None

    return alerts.iloc[0]


def count_episodes(flags):
    # An episode starts when an alert becomes True
    # after a False value.
    previous = flags.shift(1, fill_value=False)
    return int((flags & ~previous).sum())


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    baseline = pd.read_csv(
        BASELINE_DIR / "rms_baseline_scores.csv",
        parse_dates=["timestamp"],
    )

    ml = pd.read_csv(
        ML_DIR / "isolation_forest_scores.csv",
        parse_dates=["timestamp"],
    )

    with (
        BASELINE_DIR / "rms_baseline_settings.json"
    ).open(encoding="utf-8") as file:
        rms_settings = json.load(file)

    with (
        ML_DIR / "settings.json"
    ).open(encoding="utf-8") as file:
        ml_settings = json.load(file)

    rms_threshold = float(rms_settings["threshold"])
    ml_threshold = float(ml_settings["score_threshold"])

    if (
        baseline["source_file"].duplicated().any()
        or ml["source_file"].duplicated().any()
    ):
        raise ValueError("Duplicate source files found.")

    if set(baseline["source_file"]) != set(
        ml["source_file"]
    ):
        raise ValueError(
            "Baseline and ML recording sets do not match."
        )

    baseline = baseline.rename(
        columns={
            "persistent_alert": "rms_persistent_alert"
        }
    )

    data = baseline[
        [
            "source_file",
            "timestamp",
            "recording_number",
            "elapsed_hours",
            "split",
            "rms",
            "rms_exceedance",
            "rms_persistent_alert",
        ]
    ].merge(
        ml[
            [
                "source_file",
                "anomaly_score",
                "ml_exceedance",
                "ml_persistent_alert",
                "crest_factor",
                "kurtosis_pearson",
            ]
        ],
        on="source_file",
        how="inner",
        validate="one_to_one",
    )

    data = data.sort_values(
        "recording_number"
    ).reset_index(drop=True)

    if not np.array_equal(
        data["recording_number"].to_numpy(),
        np.arange(1, 985),
    ):
        raise ValueError(
            "Unexpected recording count or order."
        )

    boolean_columns = [
        "rms_exceedance",
        "rms_persistent_alert",
        "ml_exceedance",
        "ml_persistent_alert",
    ]

    for column in boolean_columns:
        data[column] = read_boolean(data[column])

    evaluation = data.loc[
        data["split"] == "evaluation"
    ].copy()

    rms_first = first_alert(
        data, "rms_persistent_alert"
    )

    ml_first = first_alert(
        data, "ml_persistent_alert"
    )

    if rms_first is None or ml_first is None:
        raise ValueError(
            "Both methods must have an evaluation alert "
            "for this comparison script."
        )

    delay_hours = (
        ml_first["timestamp"] - rms_first["timestamp"]
    ).total_seconds() / 3600.0

    records = []

    for name, raw_column, persistent_column in [
        (
            "RMS",
            "rms_exceedance",
            "rms_persistent_alert",
        ),
        (
            "Isolation Forest",
            "ml_exceedance",
            "ml_persistent_alert",
        ),
    ]:
        first = first_alert(data, persistent_column)

        records.append({
            "method": name,
            "evaluation_exceedances": int(
                evaluation[raw_column].sum()
            ),
            "persistent_alert_rows": int(
                evaluation[persistent_column].sum()
            ),
            "persistent_alert_episodes": count_episodes(
                evaluation[persistent_column]
            ),
            "first_alert_recording": int(
                first["recording_number"]
            ),
            "first_alert_timestamp": str(
                first["timestamp"]
            ),
            "first_alert_elapsed_hours": float(
                first["elapsed_hours"]
            ),
        })

    summary = pd.DataFrame(records)

    summary.to_csv(
        OUTPUT_DIR / "alert_comparison_summary.csv",
        index=False,
    )

    # Include context before and after both first alerts.
    start_hour = max(
        0.0,
        min(
            rms_first["elapsed_hours"],
            ml_first["elapsed_hours"],
        ) - 10.0,
    )

    end_hour = min(
        data["elapsed_hours"].max(),
        max(
            rms_first["elapsed_hours"],
            ml_first["elapsed_hours"],
        ) + 10.0,
    )

    region = data.loc[
        data["elapsed_hours"].between(
            start_hour, end_hour
        )
    ]

    region.to_csv(
        OUTPUT_DIR / "first_alert_region.csv",
        index=False,
    )

    fig, axes = plt.subplots(
        4, 1, figsize=(12, 12), sharex=True
    )

    axes[0].plot(
        region["elapsed_hours"],
        region["rms"],
        label="RMS",
    )
    axes[0].axhline(
        rms_threshold,
        color="red",
        linestyle="--",
        label="RMS threshold",
    )
    axes[0].set_ylabel("RMS")

    axes[1].plot(
        region["elapsed_hours"],
        region["anomaly_score"],
        label="Isolation Forest score",
    )
    axes[1].axhline(
        ml_threshold,
        color="red",
        linestyle="--",
        label="ML threshold",
    )
    axes[1].set_ylabel("Anomaly score")

    axes[2].plot(
        region["elapsed_hours"],
        region["crest_factor"],
        label="Crest factor",
    )
    axes[2].set_ylabel("Crest factor")

    axes[3].plot(
        region["elapsed_hours"],
        region["kurtosis_pearson"],
        label="Pearson kurtosis",
    )
    axes[3].set_ylabel("Kurtosis")
    axes[3].set_xlabel(
        "Elapsed experiment time (hours)"
    )

    for axis in axes:
        axis.axvline(
            rms_first["elapsed_hours"],
            color="green",
            linestyle=":",
            label="First persistent RMS alert",
        )
        axis.axvline(
            ml_first["elapsed_hours"],
            color="purple",
            linestyle=":",
            label="First persistent ML alert",
        )
        axis.grid(True)
        axis.legend(fontsize=8)

    axes[0].set_title(
        "Diagnostic view around the first evaluation alerts"
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "first_alert_comparison.png",
        dpi=200,
    )

    print("ALERT COMPARISON COMPLETE")
    print(summary.to_string(index=False))
    print(
        f"\nML first-alert delay relative to RMS: "
        f"{delay_hours:.3f} hours"
    )
    print(
        "\nAn alert episode is a consecutive block of "
        "persistent-alert rows. It is not a confirmed "
        "physical fault event."
    )
    print(f"\nSaved outputs in: {OUTPUT_DIR}")

    plt.show()


if __name__ == "__main__":
    main()