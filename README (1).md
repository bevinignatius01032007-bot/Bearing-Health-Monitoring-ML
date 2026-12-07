# Bearing Health Monitoring Using Vibration Data

**BEVIN IGNATIUS | Electrical Engineering | NIT Kurukshetra**

This project performs a retrospective bearing-health analysis using vibration
recordings from the NASA/IMS Bearing Dataset. It compares a simple statistical
RMS threshold method with an unsupervised Isolation Forest anomaly-detection
model and provides a Streamlit dashboard for exploring the saved results.

The project is intended for educational and research purposes. It does not
perform live condition monitoring and does not provide a certified diagnosis
of bearing health or failure.

## Project Overview

Rolling-element bearings can develop faults gradually during operation.
Vibration signals often change as degradation progresses. This project uses
vibration features extracted from individual recordings to study whether an
anomaly-detection approach can identify a later persistent change compared
with a fixed RMS threshold.

Two approaches are compared:

1. **RMS baseline**
   - Uses the root mean square (RMS) of each vibration recording.
   - A fixed threshold is calculated from the calibration period.
   - A persistent alert is raised after three consecutive recordings exceed
     the threshold.

2. **Isolation Forest**
   - Uses selected vibration features as inputs.
   - Is trained only on the assumed healthy reference period.
   - Produces an anomaly score for each later recording.
   - A fixed threshold is calculated from the calibration period.
   - A persistent alert is raised after three consecutive recordings exceed
     the threshold.

The analysis is retrospective. The dashboard replays saved results rather than
performing real-time inference.

## Dataset

The project uses the NASA/IMS Bearing Dataset.

- The dataset contains vibration-signal snapshots recorded at regular
  intervals.
- Each recording contains vibration measurements from four bearings.
- This analysis focuses on **Bearing 1**.
- Each recording contains 20,480 samples.
- The sampling rate used in feature extraction is 20,000 Hz.
- The dataset contains 984 recordings in total.

The recordings are divided chronologically:

| Period | Recordings | Count | Purpose |
|---|---:|---:|---|
| Reference | 1-200 | 200 | Used to fit the Isolation Forest model |
| Calibration | 201-300 | 100 | Used to calculate alert thresholds |
| Evaluation | 301-984 | 684 | Used to observe alerts and compare methods |

The reference and calibration periods are assumed, but not certified, to be
healthy. No verified fault-onset timestamp or confirmed health label is used
in this project.

## Methods

### Feature extraction

The raw vibration recordings are processed to create a feature table. The
main feature used in the RMS baseline is:

`RMS = sqrt((1 / N) * sum(x_i^2))`

where `x_i` is a vibration-sample value and `N` is the number of samples in
the recording.

Additional vibration features may be extracted for the Isolation Forest model.
The exact features depend on the configuration used in
`src/extract_features.py`.

### RMS baseline

The RMS baseline uses a fixed threshold calculated from the 99th percentile of
the RMS values in the calibration period.

A recording is marked as an RMS exceedance when:

`RMS > Threshold`

A persistent alert is marked when three consecutive recordings exceed the
threshold. Persistence is evaluated separately within each chronological
split.

### Isolation Forest

The Isolation Forest is an unsupervised anomaly-detection method. It is fitted
using data from the reference period only.

The model assigns an anomaly score to each recording. A higher score indicates
that the recording is more unusual relative to the reference-period data.

A recording is marked as an ML exceedance when its anomaly score is above the
calibration-period threshold.

A persistent ML alert is marked when three consecutive recordings exceed the
threshold. Persistence is evaluated separately within each chronological
split.

## Main Results

The following results were obtained using the 99th-percentile calibration
threshold and a persistence requirement of three consecutive exceedances.

| Method | First persistent evaluation alert | Recording number | Elapsed time |
|---|---:|---:|---:|
| RMS baseline | 2004-02-16 02:02:39 | 526 | 87.500 hours |
| Isolation Forest | 2004-02-16 12:32:39 | 589 | 98.000 hours |

The Isolation Forest persistent alert occurred 63 recordings, or 10.5 hours,
after the RMS persistent alert in this particular retrospective run.

### Exceedance summary

| Period | RMS exceedances | RMS exceedance rate | ML exceedances | ML exceedance rate |
|---|---:|---:|---:|---:|
| Reference | 22 / 200 | 11.00% | 5 / 200 | 2.50% |
| Calibration | 1 / 100 | 1.00% | 1 / 100 | 1.00% |
| Evaluation | 466 / 684 | 68.13% | 389 / 684 | 56.87% |

The reference-period exceedance rate for the Isolation Forest should not be
interpreted as independent validation performance because the model was fitted
on the reference period.

## Important Limitations

These limitations must be considered when interpreting the results.

- The project does not use verified fault-onset labels.
- The project does not use confirmed healthy labels.
- An exceedance is not proof of a physical bearing fault.
- A persistent alert is not proof of a physical bearing fault.
- The absence of an alert does not prove that a bearing is healthy.
- The RMS and Isolation Forest results cannot be described as false alarms
  without verified ground-truth labels.
- The results do not establish classification accuracy, model superiority, or
  warning time before failure.
- The analysis is based on one retrospective run of one bearing from one
  dataset.
- The Isolation Forest was trained on the reference period, so its reference
  exceedance rate is in-sample rather than independent validation.
- The dashboard replays saved results and does not perform live monitoring.
- The anomaly score is not a probability of failure.
- Amplitude units should not be interpreted as physical units unless the
  dataset measurement units have been verified.

## Project Structure

```text
BEARING_HEALTH_ML/
|
|-- app.py
|-- README.md
|-- requirements.txt
|
|-- .venv/
|
|-- data/
|   |-- raw/
|   `-- processed/
|
|-- src/
|   |-- extract_features.py
|   |-- baseline_rms.py
|   |-- train_isolation_forest.py
|   |-- compare_alerts.py
|   |-- inspect_recording.py
|   `-- threshold_sensitivity.py
|
`-- results/
    |-- rms_baseline/
    |-- isolation_forest/
    |-- alert_comparison/
    |-- threshold_sensitivity/
    |-- bearing1_feature_trends/
    `-- first_recording/
```

## Required Files

The Streamlit dashboard expects the following saved result files:

```text
results/rms_baseline/rms_baseline_scores.csv
results/rms_baseline/rms_baseline_settings.json

results/isolation_forest/isolation_forest_scores.csv
results/isolation_forest/settings.json
```

The dashboard also uses the original raw recordings for the waveform viewer.
The raw recordings must remain in their original location under:

```text
data/raw/
```

Do not rename or move the raw recording files after feature extraction,
because the saved feature table contains paths to the original recordings.

## Installation

Create and activate a Python virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

Install the required packages:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If `requirements.txt` is not available, install the main packages manually:

```powershell
.\.venv\Scripts\python.exe -m pip install numpy pandas matplotlib scikit-learn streamlit
```

## How to Run the Analysis

Run the scripts in the following order from the project root.

### 1. Extract features

```powershell
.\.venv\Scripts\python.exe src\extract_features.py
```

This creates the processed feature table:

```text
data/processed/bearing1_features.csv
```

### 2. Run the RMS baseline

```powershell
.\.venv\Scripts\python.exe src\baseline_rms.py
```

This creates RMS scores, summary statistics, split information, settings, and
a plot in:

```text
results/rms_baseline/
```

### 3. Train the Isolation Forest

```powershell
.\.venv\Scripts\python.exe src\train_isolation_forest.py
```

This creates ML scores, summary statistics, settings, and related outputs in:

```text
results/isolation_forest/
```

### 4. Compare alerts

```powershell
.\.venv\Scripts\python.exe src\compare_alerts.py
```

This compares the RMS and Isolation Forest alert results.

### 5. Run threshold sensitivity

```powershell
.\.venv\Scripts\python.exe src\threshold_sensitivity.py
```

This examines how the alert results change when different threshold
percentiles are used.

## How to Run the Dashboard

Start the Streamlit dashboard using:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

After the dashboard starts, open the local address shown in the terminal,
usually:

```text
http://localhost:8501
```

To stop the dashboard, press:

```text
Ctrl + C
```

in the terminal.

## Dashboard Features

The dashboard allows the user to select a recording number from 1 to 984.

For the selected recording, it displays:

- Recording number.
- Timestamp.
- Elapsed experiment time.
- Dataset period.
- RMS value.
- Isolation Forest anomaly score.
- RMS alert status.
- ML alert status.

It also displays:

- RMS history up to the selected recording.
- Isolation Forest anomaly-score history up to the selected recording.
- RMS threshold line.
- ML anomaly-score threshold line.
- Recent recordings table.
- Downloadable CSV of results up to the selected recording.
- Original vibration waveform for the selected recording.
- A short zoomed view of the beginning of the selected recording.
- RMS calculated directly from the raw signal.
- A check that the raw-signal RMS matches the saved feature value.

The dashboard is a retrospective exploration tool. It does not make live
predictions or provide a certified health diagnosis.

## Reproducibility

The RMS baseline was rerun after the initial analysis. The rerun produced the
same results:

- 984 recordings.
- RMS threshold: 0.078834.
- 22 reference exceedances.
- 1 calibration exceedance.
- 466 evaluation exceedances.
- 449 persistent-alert rows.
- First persistent evaluation alert at recording 526.

This indicates that the RMS baseline results are reproducible under the same
data, settings, and processing steps.

The Isolation Forest reproducibility check should be completed before making
strong claims about the ML results. If the model uses a fixed random seed and
the same input features, settings, and data order, the saved scores should be
reproducible.

## Future Work

The following improvements can extend this project.

### 1. Add confirmed failure labels

The current analysis does not have verified fault-onset labels. Future work
should use documented failure information, inspection reports, or expert
labels to evaluate whether alerts correspond to actual degradation.

This would allow proper evaluation of:

- Detection delay.
- False-alarm rate.
- Missed-alarm rate.
- Precision and recall.
- Alert reliability.

### 2. Evaluate all four bearings

This project currently focuses on Bearing 1. Future work can extend the
pipeline to Bearings 2, 3, and 4.

This would help determine whether the method generalises across bearings or
works only for a particular degradation pattern.

### 3. Use frequency-domain features

The current analysis mainly uses time-domain vibration features. Future work
can add frequency-domain features, such as:

- FFT-based spectral features.
- Welch power spectral density.
- Band energy.
- Spectral kurtosis.
- Envelope spectrum features.
- Bearing fault-frequency indicators.

These features may help identify fault-related vibration patterns that are not
visible in RMS alone.

### 4. Add more machine-learning models

The Isolation Forest can be compared with additional anomaly-detection
methods, including:

- Local Outlier Factor.
- One-Class SVM.
- Autoencoder.
- Variational autoencoder.
- LSTM autoencoder.
- Principal Component Analysis-based reconstruction error.
- Density-based methods.

Each model should use the same chronological split and persistence rule so
that the comparison remains fair.

### 5. Develop a health-index score

Instead of using a single threshold, future work can create a continuous
health index from multiple features.

A health index could combine:

- RMS trend.
- Kurtosis.
- Crest factor.
- Spectral features.
- Isolation Forest score.
- Rolling statistics.

A health index may provide a smoother indication of degradation than a binary
alert.

### 6. Add remaining useful life estimation

Once reliable degradation labels or a validated health index are available,
the project can be extended to estimate remaining useful life (RUL).

Possible approaches include:

- Regression-based RUL prediction.
- Survival analysis.
- Degradation-trend modelling.
- Deep-learning sequence models.

RUL prediction requires careful validation and should not be claimed without
proper test data.

### 7. Improve threshold selection

The current thresholds use the 99th percentile of calibration-period values.
Future work can study threshold-selection methods such as:

- Different percentile values.
- Rolling thresholds.
- Robust statistical thresholds.
- Control-chart-based thresholds.
- Quantile regression.
- Change-point detection.

Threshold sensitivity should be reported rather than selecting only one
threshold.

### 8. Add uncertainty estimation

Future work can estimate uncertainty in the anomaly score and alert decision.

Possible methods include:

- Bootstrap resampling.
- Ensemble models.
- Conformal prediction.
- Probabilistic anomaly detection.
- Confidence intervals for feature trends.

This would make the alert system more informative than a simple yes/no alert.

### 9. Add live data ingestion

The current dashboard replays saved results. Future work can extend it to
accept new vibration recordings and calculate features in real time.

A live system would require:

- A data-acquisition interface.
- Feature extraction during streaming.
- Model inference.
- Alert storage.
- Dashboard updates.
- Logging and audit trails.

### 10. Deploy the dashboard

The dashboard can be deployed using a cloud service or an internal server.

Possible deployment options include:

- Streamlit Community Cloud.
- Docker container deployment.
- Local network deployment.
- Cloud virtual machine deployment.

Before deployment, credentials, dataset paths, and private data should be
handled securely.

## Intended Use

This project is suitable for:

- Learning vibration-based condition monitoring.
- Studying unsupervised anomaly detection.
- Comparing simple statistical baselines with machine-learning methods.
- Demonstrating a reproducible analysis pipeline.
- Exploring saved bearing-health analysis results.

It is not suitable, in its current form, for safety-critical industrial
decision-making, certified fault diagnosis, or automatic maintenance action.
