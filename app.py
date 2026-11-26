import glob
import os
import joblib
import librosa
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def get_window_features(wav_path, window_sec=0.5, hop_sec=0.25):
    """Slice an audio file into short windows and extract features from each window."""
    audio, sr = librosa.load(wav_path, sr=22050, mono=True)
    win_len = int(window_sec * sr)
    hop_len = int(hop_sec * sr)

    if len(audio) < win_len:
        audio = np.pad(audio, (0, win_len - len(audio)))

    window_features = []
    for start in range(0, len(audio) - win_len + 1, hop_len):
        chunk = audio[start : start + win_len]

        mfcc = librosa.feature.mfcc(y=chunk, sr=sr, n_mfcc=13)
        mfcc_avg = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)

        loudness = np.mean(librosa.feature.rms(y=chunk))
        brightness = np.mean(librosa.feature.spectral_centroid(y=chunk, sr=sr))
        zcr = np.mean(librosa.feature.zero_crossing_rate(y=chunk))

        window_features.append(np.hstack([mfcc_avg, mfcc_std, loudness, brightness, zcr]))

    return np.array(window_features)


def load_folder_windows(folder_name):
    files = sorted(glob.glob(os.path.join(folder_name, "*.wav")))
    all_windows = []
    per_file_windows = []
    for file in files:
        feats = get_window_features(file)
        all_windows.append(feats)
        per_file_windows.append((os.path.basename(file), feats))
    return np.vstack(all_windows), per_file_windows


def save_comparison_plot(model, normal_list, fault_list, out_path="anomaly_plot.png"):
    """Plot window novelty scores for a normal clip vs. the highest-anomaly fault clip."""
    if not normal_list or not fault_list:
        return

    norm_name, norm_feats = normal_list[0]
    norm_scores = model.decision_function(norm_feats)

    # Pick the fault clip with the highest percentage of anomalous windows
    best_fault = max(
        fault_list,
        key=lambda item: np.mean(model.predict(item[1]) == -1)
    )
    fault_name, fault_feats = best_fault
    fault_scores = model.decision_function(fault_feats)

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=False)

    axes[0].plot(norm_scores, marker="o", linewidth=1.5)
    axes[0].axhline(0, linestyle="--", linewidth=1)
    axes[0].set_title(f"Normal Clip: {norm_name}")
    axes[0].set_ylabel("Novelty Score")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(fault_scores, marker="o", linewidth=1.5)
    axes[1].axhline(0, linestyle="--", linewidth=1)
    axes[1].set_title(f"Highest-Anomaly Test Clip: {fault_name}")
    axes[1].set_xlabel("Window Index (0.5s window, 0.25s hop)")
    axes[1].set_ylabel("Novelty Score")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"\nSaved comparison plot to {out_path}")


# 1. Train ONLY on windows from "normal" sounds
X_normal, normal_list = load_folder_windows("normal")
print(f"Loaded {len(normal_list)} normal files -> {len(X_normal)} training windows.")

model = make_pipeline(
    StandardScaler(),
    IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
)
model.fit(X_normal)
joblib.dump(model, "model.joblib")
print("Model trained and saved!\n")

# 2. Check normal files (sanity check)
print("--- Checking Normal Files ---")
for fname, feats in normal_list:
    scores = model.decision_function(feats)
    worst_score = np.min(scores)
    print(f"{fname:20s} | lowest window score: {worst_score:+.3f}")

# 3. Check fault files
_, fault_list = load_folder_windows("fault")
print("\n--- Checking Fault Files ---")
for fname, feats in fault_list:
    scores = model.decision_function(feats)
    preds = model.predict(feats)
    anomaly_ratio = np.mean(preds == -1) * 100
    worst_score = np.min(scores)
    status = "NOVELTY / FAULT DETECTED" if anomaly_ratio >= 20 else "NORMAL"
    print(f"{fname:20s} | {status:24s} | anomalous windows: {anomaly_ratio:5.1f}% | lowest score: {worst_score:+.3f}")

# 4. Save visual comparison plot
save_comparison_plot(model, normal_list, fault_list, "anomaly_plot.png")