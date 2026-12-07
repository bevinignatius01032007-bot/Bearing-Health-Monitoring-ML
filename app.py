from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "data" / "raw"

SAMPLING_RATE_HZ = 20_000
EXPECTED_SAMPLES = 20_480
EXPECTED_CHANNELS = 4
CHANNEL_INDEX = 0

BASELINE_DIR = (
    PROJECT_DIR / "results" / "rms_baseline"
)

ML_DIR = (
    PROJECT_DIR / "results" / "isolation_forest"
)


st.set_page_config(
    page_title="Bearing Health Monitoring",
    layout="wide",
)


def read_boolean(series):
    values = series.astype(str).str.lower()

    if not values.isin(["true", "false"]).all():
        raise ValueError(
            f"Invalid Boolean values in {series.name}."
        )

    return values.eq("true")


def load_results():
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

    data = baseline[
        [
            "source_file",
            "timestamp",
            "recording_number",
            "elapsed_hours",
            "split",
            "rms",
            "rms_exceedance",
            "persistent_alert",
        ]
    ].rename(
        columns={
            "persistent_alert": "rms_persistent_alert"
        }
    ).merge(
        ml[
            [
                "source_file",
                "timestamp",
                "anomaly_score",
                "ml_exceedance",
                "ml_persistent_alert",
            ]
        ],
        on="source_file",
        how="inner",
        validate="one_to_one",
        suffixes=("", "_ml"),
    )

    if not data["timestamp"].equals(
        data["timestamp_ml"]
    ):
        raise ValueError(
            "Baseline and ML timestamps do not match."
        )

    data = (
        data.drop(columns="timestamp_ml")
        .sort_values("recording_number")
        .reset_index(drop=True)
    )

    if not np.array_equal(
        data["recording_number"].to_numpy(),
        np.arange(1, 985),
    ):
        raise ValueError(
            "Expected recordings numbered 1 through 984."
        )

    for column in [
        "rms_exceedance",
        "rms_persistent_alert",
        "ml_exceedance",
        "ml_persistent_alert",
    ]:
        data[column] = read_boolean(data[column])

    return data, rms_settings, ml_settings

def load_raw_recording(relative_file):
    raw_root = RAW_DIR.resolve()

    recording_path = (
        raw_root / str(relative_file)
    ).resolve()

    # Only allow recordings located inside data/raw.
    if raw_root not in recording_path.parents:
        raise ValueError(
            "The recording path is outside data/raw."
        )

    if not recording_path.is_file():
        raise FileNotFoundError(
            f"Raw recording not found: {recording_path}. "
            "Keep the extracted dataset in its original "
            "location inside data/raw."
        )

    recording = np.loadtxt(recording_path)

    expected_shape = (
        EXPECTED_SAMPLES,
        EXPECTED_CHANNELS,
    )

    if recording.shape != expected_shape:
        raise ValueError(
            f"Unexpected recording shape: "
            f"{recording.shape}; expected {expected_shape}."
        )

    if not np.isfinite(recording).all():
        raise ValueError(
            "The raw recording contains invalid values."
        )

    return recording[:, CHANNEL_INDEX]

def show_alert_status(label, active):
    if active:
        st.warning(f"{label}: persistent alert active")
    else:
        st.info(
            f"{label}: no persistent alert at this recording"
        )


st.title("Bearing Health Monitoring")
st.caption(
    "BEVIN IGNATIUS | Electrical Engineering | "
    "NIT Kurukshetra"
)

st.info(
    "Retrospective replay of saved IMS bearing results. "
    "This application does not read a live sensor or "
    "run inference on newly uploaded recordings."
)

try:
    data, rms_settings, ml_settings = load_results()
except Exception as error:
    st.error(f"Could not load project results: {error}")
    st.stop()

rms_threshold = float(rms_settings["threshold"])
ml_threshold = float(ml_settings["score_threshold"])

st.sidebar.header("Recording selection")

selected_recording = st.sidebar.slider(
    "Recording number",
    min_value=1,
    max_value=len(data),
    value=526,
    step=1,
)

selected = data.iloc[selected_recording - 1]

visible = data.iloc[:selected_recording].copy()

st.sidebar.write(
    "Charts show only recordings up to the selected point."
)

st.sidebar.write(
    "Thresholds are fixed from the original calibration."
)

st.sidebar.caption(
    "Historical reference-period scores are retrospective; "
    "the model was fitted using the complete reference period."
)

st.subheader("Selected recording")

column1, column2, column3 = st.columns(3)

column1.metric(
    "Recording",
    int(selected["recording_number"]),
)

column2.metric(
    "Elapsed experiment time",
    f"{selected['elapsed_hours']:.2f} h",
)

column3.metric(
    "Period",
    str(selected["split"]).capitalize(),
)

st.write(
    "Timestamp:",
    selected["timestamp"].strftime("%Y-%m-%d %H:%M:%S"),
)

st.caption(f"Source: {selected['source_file']}")

column1, column2 = st.columns(2)

column1.metric(
    "RMS",
    f"{selected['rms']:.6f}",
)

column2.metric(
    "Isolation Forest anomaly score",
    f"{selected['anomaly_score']:.6f}",
)

show_alert_status(
    "RMS",
    bool(selected["rms_persistent_alert"]),
)

show_alert_status(
    "Isolation Forest",
    bool(selected["ml_persistent_alert"]),
)

st.caption(
    "No persistent alert does not certify a healthy bearing. "
    "An alert does not confirm a physical fault."
)

st.subheader("Original vibration recording")

st.caption(
    "Bearing 1, first recorded channel. "
    "The horizontal axis below is time within this "
    "recording, not elapsed experiment time."
)

with st.expander(
    "Open waveform viewer",
    expanded=False,
):
    show_waveform = st.checkbox(
        "Load the selected raw recording",
        value=False,
    )

    if show_waveform:
        try:
            signal = load_raw_recording(
                selected["source_file"]
            )
        except Exception as error:
            st.error(
                f"Could not load the waveform: {error}"
            )
        else:
            time_s = (
                np.arange(len(signal))
                / SAMPLING_RATE_HZ
            )

            raw_rms = float(
                np.sqrt(np.mean(signal ** 2))
            )

            raw_peak_to_peak = float(
                np.ptp(signal)
            )

            column1, column2 = st.columns(2)

            column1.metric(
                "RMS calculated from raw signal",
                f"{raw_rms:.6f}",
            )

            column2.metric(
                "Raw peak-to-peak amplitude",
                f"{raw_peak_to_peak:.6f}",
            )

            rms_matches = np.isclose(
                raw_rms,
                float(selected["rms"]),
                rtol=1e-6,
                atol=1e-9,
            )

            if rms_matches:
                st.success(
                    "Raw-signal RMS matches the saved "
                    "feature value."
                )
            else:
                st.error(
                    "Raw-signal RMS does not match the "
                    "saved feature value. Check the "
                    "recording path and feature files "
                    "before interpreting the results."
                )

            zoom_ms = st.slider(
                "Zoom length from the start of the recording (ms)",
                min_value=10,
                max_value=200,
                value=50,
                step=10,
            )

            zoom_samples = min(
                len(signal),
                int(
                    zoom_ms
                    * SAMPLING_RATE_HZ
                    / 1000
                ),
            )

            fig, axes = plt.subplots(
                2,
                1,
                figsize=(11, 6),
            )

            axes[0].plot(
                time_s,
                signal,
                linewidth=0.6,
            )

            axes[0].set_title(
                "Complete selected recording"
            )
            axes[0].set_xlabel(
                "Time within recording (s)"
            )
            axes[0].set_ylabel(
                "Recorded amplitude"
            )

            axes[1].plot(
                time_s[:zoom_samples] * 1000,
                signal[:zoom_samples],
                linewidth=0.8,
            )

            axes[1].set_title(
                f"First {zoom_ms} milliseconds"
            )
            axes[1].set_xlabel(
                "Time within recording (ms)"
            )
            axes[1].set_ylabel(
                "Recorded amplitude"
            )

            for axis in axes:
                axis.grid(True)

            fig.tight_layout()

            st.pyplot(fig)
            plt.close(fig)

            st.caption(
                f"Samples: {len(signal):,} | "
                f"Sampling rate used: "
                f"{SAMPLING_RATE_HZ:,} Hz"
            )

            st.caption(
                "Amplitude units are left unspecified "
                "until the dataset measurement units "
                "are confirmed."
            )

st.subheader("RMS history")

rms_chart = visible[
    ["elapsed_hours", "rms"]
].copy()

rms_chart["threshold"] = rms_threshold

st.line_chart(
    rms_chart.set_index("elapsed_hours"),
)

st.caption(
    f"RMS threshold: {rms_threshold:.6f}. "
    "Horizontal axis: elapsed experiment hours."
)

st.subheader("ML anomaly-score history")

ml_chart = visible[
    ["elapsed_hours", "anomaly_score"]
].copy()

ml_chart["threshold"] = ml_threshold

st.line_chart(
    ml_chart.set_index("elapsed_hours"),
)

st.caption(
    f"ML threshold: {ml_threshold:.6f}. "
    "Higher scores mean more unusual relative to the "
    "reference model, not a calibrated damage severity."
)

st.subheader("Recent recordings")

display_columns = [
    "recording_number",
    "timestamp",
    "split",
    "rms",
    "rms_exceedance",
    "rms_persistent_alert",
    "anomaly_score",
    "ml_exceedance",
    "ml_persistent_alert",
]

st.dataframe(
    visible[display_columns].tail(20),
)

st.download_button(
    label="Download results up to selected recording",
    data=visible.to_csv(index=False).encode("utf-8"),
    file_name=(
        f"bearing_results_through_"
        f"{selected_recording}.csv"
    ),
    mime="text/csv",
)

with st.expander("Method and limitations"):
    st.write(
        "Reference: recordings 1–200. "
        "Calibration: recordings 201–300. "
        "Later evaluation: recordings 301–984."
    )

    st.write(
        "Thresholds use the calibration 99th percentile. "
        "Persistent alerts require three consecutive "
        "exceedances and reset at split boundaries."
    )

    st.write(
        "Early periods are presumed reference conditions, "
        "not certified healthy labels. No verified "
        "fault-onset timestamp is used."
    )

    st.write(
        "This is one retrospectively inspected experiment. "
        "The results do not establish classification "
        "accuracy or generalization to unseen machines."
    )