import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

from dataset import DeepfakeDataset
from models.xception_baseline import XceptionBaseline

BATCH_SIZE = 16
RESULTS_DIR = Path("results/baseline")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

test_dataset = DeepfakeDataset("datasets/Celeb-DF/processed/test")
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

model = XceptionBaseline(num_classes=2)
model.load_state_dict(torch.load("training/checkpoints/cnn_baseline.pth", map_location=device))
model.to(device)
model.eval()

all_labels = []
all_preds = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)

        outputs = model(images)
        _, preds = torch.max(outputs, 1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

accuracy = accuracy_score(all_labels, all_preds)
precision = precision_score(all_labels, all_preds)
recall = recall_score(all_labels, all_preds)
f1 = f1_score(all_labels, all_preds)
cm = confusion_matrix(all_labels, all_preds)

metrics_df = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1-score"],
    "Value": [accuracy, precision, recall, f1]
})

metrics_df.to_csv(RESULTS_DIR / "cnn_baseline_metrics.csv", index=False)

report = classification_report(
    all_labels,
    all_preds,
    target_names=["Real", "Fake"]
)

with open(RESULTS_DIR / "cnn_baseline_report.txt", "w") as f:
    f.write("CNN Baseline Evaluation Report\n")
    f.write("==============================\n\n")
    f.write("Dataset: Celeb-DF v2 controlled subset\n")
    f.write("Model: CNN baseline\n\n")
    f.write("Metrics:\n")
    f.write(f"Accuracy:  {accuracy * 100:.2f}%\n")
    f.write(f"Precision: {precision * 100:.2f}%\n")
    f.write(f"Recall:    {recall * 100:.2f}%\n")
    f.write(f"F1-score:  {f1 * 100:.2f}%\n\n")
    f.write("Classification Report:\n")
    f.write(report)
    f.write("\nConfusion Matrix:\n")
    f.write(str(cm))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Real", "Fake"]
)

disp.plot()
plt.title("CNN Baseline Confusion Matrix")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "cnn_baseline_confusion_matrix.png")
plt.close()

plt.figure(figsize=(6, 4))
plt.bar(metrics_df["Metric"], metrics_df["Value"])
plt.ylim(0, 1.05)
plt.title("CNN Baseline Evaluation Metrics")
plt.ylabel("Score")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "cnn_baseline_metrics_bar_chart.png")
plt.close()

print("Baseline evaluation report generated.")
print(f"Saved results to: {RESULTS_DIR}")