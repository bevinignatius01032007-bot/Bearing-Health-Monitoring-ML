from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]

BASELINE_PATH = (
    PROJECT_DIR / "results" / "rms_baseline"
    / "rms_baseline_scores.csv"
)

ML_PATH = (
    PROJECT_DIR / "results" / "isolation_forest"
    / "isolation_forest_scores.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR / "results" / "threshold_sensitivity"
)

QUANTILES = [0.95, 0.975, 0.99]
PERSISTENCE = 3


def persistent_alerts(exceedances, splits):
    frame = pd.DataFrame({
        "exceedance": exceedances,
        "split": splits,
    })

    return (
        frame.groupby("split", sort=False)["exceedance"]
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


def episode_count(flags):
    previous = flags.shift(1, fill_value=False)
    return int((flags & ~previous).sum())


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    baseline = pd.read_csv(
        BASELINE_PATH,
        parse_dates=["timestamp"],
    )

    ml = pd.read_csv(
        ML_PATH,
        parse_dates=["timestamp"],
    )

    if (
        baseline["source_file"].duplicated().any()
        or ml["source_file"].duplicated().any()
    ):
        raise ValueError("Duplicate source files found.")

    if set(baseline["source_file"]) != set(
        ml["source_file"]
    ):
        raise ValueError(
            "Baseline and ML recording sets differ."
        )

    data = baseline[
        [
            "source_file",
            "timestamp",
            "recording_number",
            "elapsed_hours",
            "split",
            "rms",
        ]
    ].merge(
        ml[["source_file", "anomaly_score"]],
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
        raise ValueError("Unexpected split assignments.")

    if not np.isfinite(
        data[["rms", "anomaly_score"]].to_numpy()
    ).all():
        raise ValueError("Invalid score values.")

    calibration = data["split"] == "calibration"
    reference = data["split"] == "reference"
    evaluation = data["split"] == "evaluation"

    rows = []

    for method, score_column in [
        ("RMS", "rms"),
        ("Isolation Forest", "anomaly_score"),
    ]:
        for quantile in QUANTILES:
            threshold = float(
                data.loc[calibration, score_column]
                .quantile(quantile)
            )

            exceedances = data[score_column] > threshold

            persistent = persistent_alerts(
                exceedances,
                data["split"],
            )

            evaluation_alerts = data.loc[
                evaluation & persistent
            ]

            if evaluation_alerts.empty:
                first_recording = None
                first_timestamp = None
                first_elapsed_hours = None
            else:
                first = evaluation_alerts.iloc[0]
                first_recording = int(
                    first["recording_number"]
                )
                first_timestamp = str(first["timestamp"])
                first_elapsed_hours = float(
                    first["elapsed_hours"]
                )

            rows.append({
                "method": method,
                "calibration_percentile": quantile * 100,
                "threshold": threshold,
                "reference_exceedance_percent": (
                    100 * exceedances.loc[reference].mean()
                ),
                "reference_persistent_rows": int(
                    persistent.loc[reference].sum()
                ),
                "calibration_exceedance_percent": (
                    100 * exceedances.loc[calibration].mean()
                ),
                "evaluation_exceedance_percent": (
                    100 * exceedances.loc[evaluation].mean()
                ),
                "evaluation_persistent_rows": int(
                    persistent.loc[evaluation].sum()
                ),
                "evaluation_alert_episodes": episode_count(
                    persistent.loc[evaluation]
                ),
                "first_evaluation_alert_recording": (
                    first_recording
                ),
                "first_evaluation_alert_timestamp": (
                    first_timestamp
                ),
                "first_evaluation_alert_elapsed_hours": (
                    first_elapsed_hours
                ),
            })

    summary = pd.DataFrame(rows)

    output_path = (
        OUTPUT_DIR / "threshold_sensitivity_summary.csv"
    )
    summary.to_csv(output_path, index=False)

    display_columns = [
        "method",
        "calibration_percentile",
        "reference_exceedance_percent",
        "reference_persistent_rows",
        "evaluation_alert_episodes",
        "first_evaluation_alert_recording",
        "first_evaluation_alert_elapsed_hours",
    ]

    print("THRESHOLD SENSITIVITY COMPLETE")
    print(
        summary[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

    print(
        "\nReference-period results are not verified "
        "false-alarm rates. The ML model was also fitted "
        "on that period."
    )
    print(
        "This is a retrospective sensitivity analysis, "
        "not an independent validation."
    )
    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()