from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import kurtosis


PROJECT_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
RESULTS_DIR = PROJECT_DIR / "results"

EXPECTED_SAMPLES = 20_480
EXPECTED_CHANNELS = 4

SAMPLING_RATE_HZ = 20_000
CHANNEL_INDEX = 0


def parse_timestamp(path):
    try:
        return datetime.strptime(
            path.name,
            "%Y.%m.%d.%H.%M.%S",
        )
    except ValueError:
        return None


def find_recordings():
    test_dirs = sorted(
        path
        for path in RAW_DIR.rglob("2nd_test")
        if path.is_dir()
    )

    if len(test_dirs) != 1:
        raise RuntimeError(
            "Expected exactly one extracted '2nd_test' "
            f"folder inside data/raw, but found {len(test_dirs)}."
        )

    records = []

    for path in test_dirs[0].rglob("*"):
        if not path.is_file():
            continue

        timestamp = parse_timestamp(path)

        if timestamp is not None:
            records.append((timestamp, path))

    records.sort(key=lambda item: (item[0], str(item[1])))

    if not records:
        raise FileNotFoundError(
            "No timestamp-named recordings were found."
        )

    timestamps = [timestamp for timestamp, _ in records]

    if len(timestamps) != len(set(timestamps)):
        raise ValueError(
            "Duplicate recording timestamps were found. "
            "Check for duplicated files."
        )

    return records


def calculate_features(signal):
    rms = float(np.sqrt(np.mean(signal ** 2)))
    absolute_peak = float(np.max(np.abs(signal)))
    std = float(np.std(signal, ddof=0))

    if rms <= 0.0 or std <= 0.0:
        raise ValueError(
            "A zero-energy or constant signal was found. "
            "Inspect the recording before continuing."
        )

    return {
        "mean": float(np.mean(signal)),
        "std": std,
        "rms": rms,
        "peak_to_peak": float(np.ptp(signal)),
        "absolute_peak": absolute_peak,
        "crest_factor": absolute_peak / rms,
        # Pearson kurtosis: a Gaussian distribution has value 3.
        "kurtosis_pearson": float(
            kurtosis(
                signal,
                fisher=False,
                bias=False,
            )
        ),
    }


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    recordings = find_recordings()
    rows = []

    print("EXTRACTING BEARING-1 FEATURES")
    print(f"Recordings found: {len(recordings)}")
    print(f"Selected channel index: {CHANNEL_INDEX}")

    for number, (timestamp, path) in enumerate(
        recordings,
        start=1,
    ):
        data = np.loadtxt(path)

        expected_shape = (
            EXPECTED_SAMPLES,
            EXPECTED_CHANNELS,
        )

        if data.shape != expected_shape:
            raise ValueError(
                f"Unexpected shape in {path.name}: "
                f"{data.shape}; expected {expected_shape}."
            )

        if not np.isfinite(data).all():
            raise ValueError(
                f"Invalid numerical values in {path.name}."
            )

        signal = data[:, CHANNEL_INDEX]

        features = calculate_features(signal)

        if not np.isfinite(list(features.values())).all():
            raise ValueError(
                f"Invalid feature values in {path.name}."
            )

        rows.append({
            "timestamp": timestamp,
            "source_file": str(path.relative_to(RAW_DIR)),
            "bearing": 1,
            "channel_index": CHANNEL_INDEX,
            "n_samples": data.shape[0],
            "sampling_rate_hz": SAMPLING_RATE_HZ,
            **features,
        })

        if number % 100 == 0 or number == len(recordings):
            print(
                f"Processed {number}/{len(recordings)}"
            )

    features_df = pd.DataFrame(rows)

    features_df["elapsed_hours"] = (
        features_df["timestamp"]
        - features_df["timestamp"].iloc[0]
    ).dt.total_seconds() / 3600.0

    features_df["gap_minutes"] = (
        features_df["timestamp"]
        .diff()
        .dt.total_seconds()
        / 60.0
    )

    output_path = (
        PROCESSED_DIR / "bearing1_features.csv"
    )

    features_df.to_csv(output_path, index=False)

    gap_counts = (
        features_df["gap_minutes"]
        .dropna()
        .value_counts()
        .sort_index()
        .rename_axis("gap_minutes")
        .reset_index(name="count")
    )

    gap_counts.to_csv(
        RESULTS_DIR / "recording_gap_summary.csv",
        index=False,
    )

    plotted_features = [
        ("rms", "RMS"),
        ("peak_to_peak", "Peak-to-peak"),
        ("crest_factor", "Crest factor"),
        ("kurtosis_pearson", "Pearson kurtosis"),
    ]

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(11, 11),
        sharex=True,
    )

    for axis, (column, label) in zip(
        axes,
        plotted_features,
    ):
        axis.plot(
            features_df["elapsed_hours"],
            features_df[column],
            linewidth=1.0,
        )
        axis.set_ylabel(label)
        axis.grid(True)

    axes[0].set_title(
        "IMS second experiment: Bearing 1 feature trends"
    )
    axes[-1].set_xlabel(
        "Elapsed time from first recording (hours)"
    )

    fig.tight_layout()

    graph_path = (
        RESULTS_DIR / "bearing1_feature_trends.png"
    )

    fig.savefig(graph_path, dpi=200)

    first = features_df.iloc[0]

    print("\nEXTRACTION COMPLETE")
    print(f"Feature rows: {len(features_df)}")
    print(
        f"First timestamp: "
        f"{features_df['timestamp'].iloc[0]}"
    )
    print(
        f"Last timestamp: "
        f"{features_df['timestamp'].iloc[-1]}"
    )
    print(f"First RMS: {first['rms']:.6f}")
    print(
        f"First peak-to-peak: "
        f"{first['peak_to_peak']:.6f}"
    )

    print("\nRecording-gap counts:")
    print(gap_counts.to_string(index=False))

    print(f"\nSaved features: {output_path}")
    print(f"Saved graph: {graph_path}")

    plt.show()


if __name__ == "__main__":
    main()