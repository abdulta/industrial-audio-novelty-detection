# Industrial Audio Novelty Detection (Prototype)

A lightweight Python prototype for unsupervised novelty/anomaly detection on industrial machine audio using windowed spectral/timbral features and an `IsolationForest` model.

## Overview
- **Goal:** Detect unusual acoustic windows in industrial pump audio clips after training only on baseline ("normal") windows.
- **Feature Extraction (`librosa`):** Slices audio into overlapping `0.5s` windows (`0.25s` hop) and extracts 13 MFCCs (mean and standard deviation), RMS loudness, spectral centroid (brightness), and zero-crossing rate.
- **Model (`scikit-learn`):** Standardizes features with `StandardScaler` and trains an `IsolationForest` (`n_estimators=200`, `contamination=0.05`) on normal windows, saving the trained pipeline to `model.joblib`.
- **Visualization (`matplotlib`):** Generates `anomaly_plot.png` comparing window-level novelty scores across a normal reference clip and a high-anomaly test clip.

## Project Structure
```text
NOVELTY/
├── app.py
├── model.joblib
├── anomaly_plot.png
├── README.md
├── normal/     # Reference .wav clips used for training
└── fault/      # Test .wav clips evaluated for novelty
Setup & Usage
Install dependencies:

Bash
pip install numpy librosa scikit-learn joblib matplotlib
Place .wav files inside normal/ and fault/.

Run the script:

Bash
python app.py
Observations & Limitations
Data source: Tested on a subset of pump audio clips from the DCASE 2020 Challenge Task 2 evaluation archive (eval_data_test_pump.zip), where ground-truth normal/anomaly labels are not embedded in the filenames.

Sample & threshold limits: Trained on a small subset of windows with a fixed 20% anomalous-window decision rule; results on this subset are exploratory rather than a full benchmark evaluation.

Future Improvements
Evaluate on labeled development data (normal_ vs. anomaly_ clips) to report formal metrics such as ROC-AUC, precision, and recall.

Expand acoustic features (e.g., log-mel energies, spectral bandwidth/flux, or delta features) and compare IsolationForest against alternative novelty models.