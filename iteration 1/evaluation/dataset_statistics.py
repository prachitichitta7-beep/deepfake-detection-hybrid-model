from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

FRAMES_DIR = Path("datasets/Celeb-DF/frames/id0_id16_0000")
FACES_DIR = Path("datasets/Celeb-DF/faces/id0_id16_0000")
RESULTS_DIR = Path("results/statistics")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

frames_extracted = len(list(FRAMES_DIR.glob("*.jpg")))
faces_detected = len(list(FACES_DIR.glob("*.jpg")))
failed_detections = frames_extracted - faces_detected
detection_rate = (faces_detected / frames_extracted) * 100 if frames_extracted else 0

summary = {
    "Metric": [
        "Videos Processed",
        "Frames Extracted",
        "Faces Detected",
        "Failed Detections",
        "Detection Rate (%)"
    ],
    "Value": [
        1,
        frames_extracted,
        faces_detected,
        failed_detections,
        round(detection_rate, 2)
    ]
}

df = pd.DataFrame(summary)
df.to_csv(RESULTS_DIR / "preprocessing_statistics.csv", index=False)

print("\nPreprocessing Statistics")
print(df)
print(f"\nSaved CSV to: {RESULTS_DIR / 'preprocessing_statistics.csv'}")

# Bar chart
plt.figure(figsize=(7, 5))
plt.bar(["Frames Extracted", "Faces Detected", "Failed"], 
        [frames_extracted, faces_detected, failed_detections])
plt.title("Celeb-DF Preprocessing Results")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "preprocessing_bar_chart.png")
plt.close()

print(f"Saved chart to: {RESULTS_DIR / 'preprocessing_bar_chart.png'}")