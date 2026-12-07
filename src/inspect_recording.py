from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_DIR / "data" / "raw"
RESULTS_DIR = PROJECT_DIR / "results"

SAMPLING_RATE_HZ = 20_000
EXPECTED_SAMPLES = 20_480


def recording_timestamp(path):
    try:
        return datetime.strptime(
            path.name,
            "%Y.%m.%d.%H.%M.%S",
        )
    except ValueError:
        return None


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    test_dirs = sorted(
        path
        for path in RAW_DIR.rglob("2nd_test")
        if path.is_dir()
    )

    if not test_dirs:
        raise FileNotFoundError(
            "Could not find an extracted '2nd_test' folder "
            "inside data/raw. Extract the dataset first."
        )

    if len(test_dirs) > 1:
        raise RuntimeError(
            "More than one '2nd_test' folder was found. "
            "Keep only one dataset copy inside data/raw "
            "to avoid ambiguity."
        )

    test_dir = test_dirs[0]

    records = []

    for path in test_dir.rglob("*"):
        if not path.is_file():
            continue

        timestamp = recording_timestamp(path)

        if timestamp is not None:
            records.append((timestamp, path))

    records.sort(key=lambda item: (item[0], str(item[1])))

    if not records:
        raise FileNotFoundError(
            "The '2nd_test' folder was found, but no "
            "timestamp-named recording files were found. "
            "Check that the recordings are fully extracted."
        )

    timestamp, recording_path = records[0]

    data = np.loadtxt(recording_path)

    if data.ndim == 1:
        data = data[:, np.newaxis]

    if data.ndim != 2 or data.size == 0:
        raise ValueError("The recording is not a valid data matrix.")

    if not np.isfinite(data).all():
        raise ValueError(
            "The recording contains missing or infinite values."
        )

    samples, channels = data.shape

    print("FIRST RECORDING INSPECTION")
    print(f"Test directory: {test_dir}")
    print(f"Recordings found: {len(records)}")
    print(f"Selected file: {recording_path.name}")
    print(f"Timestamp: {timestamp}")
    print(f"Samples: {samples}")
    print(f"Channels: {channels}")
    print(f"Sampling rate used: {SAMPLING_RATE_HZ} Hz")

    if samples != EXPECTED_SAMPLES:
        print(
            "WARNING: Sample count differs from the "
            "documented 20,480 samples. Check the data."
        )

    # Inspect the first channel without assigning a fault label.
    signal = data[:, 0]

    time_s = np.arange(samples) / SAMPLING_RATE_HZ

    rms = float(np.sqrt(np.mean(signal ** 2)))
    peak_to_peak = float(np.ptp(signal))

    print(f"First-channel RMS: {rms:.6f}")
    print(f"First-channel peak-to-peak: {peak_to_peak:.6f}")

    inventory = pd.DataFrame({
        "timestamp": [item[0] for item in records],
        "relative_file": [
            str(item[1].relative_to(RAW_DIR))
            for item in records
        ],
    })

    inventory_path = RESULTS_DIR / "recording_inventory.csv"
    inventory.to_csv(inventory_path, index=False)

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(11, 7),
    )

    axes[0].plot(
        time_s,
        signal,
        linewidth=0.6,
    )
    axes[0].set_title(
        f"First-channel vibration: {recording_path.name}"
    )
    axes[0].set_xlabel("Time within recording (s)")
    axes[0].set_ylabel("Recorded amplitude")
    axes[0].grid(True)

    zoom_samples = min(
        samples,
        int(0.05 * SAMPLING_RATE_HZ),
    )

    axes[1].plot(
        time_s[:zoom_samples],
        signal[:zoom_samples],
        linewidth=0.8,
    )
    axes[1].set_title("First 0.05 seconds")
    axes[1].set_xlabel("Time within recording (s)")
    axes[1].set_ylabel("Recorded amplitude")
    axes[1].grid(True)

    fig.tight_layout()

    graph_path = RESULTS_DIR / "first_recording.png"
    fig.savefig(graph_path, dpi=200)

    print(f"Saved graph: {graph_path}")
    print(f"Saved inventory: {inventory_path}")

    plt.show()


if __name__ == "__main__":
    main()