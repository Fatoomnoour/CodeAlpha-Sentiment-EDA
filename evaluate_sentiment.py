import os
import platform
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

IN_CSV = "data/processed/sentiment_results.csv"
REPORT_DIR = "reports"
FIG_DIR = os.path.join(REPORT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# 1) تحميل البيانات
df = pd.read_csv(IN_CSV)

required_cols = {"review", "class", "sentiment"}
missing = required_cols - set(df.columns)
if missing:
    raise ValueError(f"Missing columns in {IN_CSV}: {missing}")

# 2) تحويل عمود class إلى Labels نصية (عدّل القواعد حسب ترميزك)
def to_label(v):
    s = str(v).strip().lower()
    if s in {"1", "pos", "positive", "p", "5", "4"}:
        return "positive"
    if s in {"0", "-1", "neg", "negative", "n"}:
        return "negative"
    return "neutral"

df["class_label"] = df["class"].apply(to_label)

# 3) الحساب
y_true = df["class_label"]
y_pred = df["sentiment"]

acc = accuracy_score(y_true, y_pred)
report_str = classification_report(y_true, y_pred, digits=4, zero_division=0)

crosstab = pd.crosstab(y_true, y_pred, dropna=False)

print(f"Accuracy: {acc:.4f}\n")
print("Classification Report:\n", report_str)
print("\nCrosstab (True x Pred):\n", crosstab)

# 4) حفظ تقرير نصّي مرتب
report_path = os.path.join(REPORT_DIR, "eval_report.txt")
with open(report_path, "w", encoding="utf-8") as f:
    f.write(f"Accuracy: {acc:.4f}\n\n")
    f.write("Classification Report:\n")
    f.write(report_str + "\n\n")
    f.write("Crosstab (True x Pred):\n")
    f.write(crosstab.to_string() + "\n")
print(f"\n[REPORT] saved → {report_path}")

# 5) رسم Confusion Matrix
labels = ["negative", "neutral", "positive"]
cm = confusion_matrix(y_true, y_pred, labels=labels)

plt.figure()
plt.imshow(cm, interpolation="nearest")
plt.title("Confusion Matrix (class vs sentiment)")
plt.colorbar()
tick_marks = np.arange(len(labels))
plt.xticks(tick_marks, labels, rotation=45, ha="right")
plt.yticks(tick_marks, labels)

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, str(cm[i, j]), ha="center", va="center")

plt.ylabel("True label (class)")
plt.xlabel("Predicted label (sentiment)")
plt.tight_layout()

fig_path = os.path.join(FIG_DIR, "confusion_matrix.png")
plt.savefig(fig_path)
plt.close()
print(f"[FIG] saved → {fig_path}")

# 6) فتح الصورة تلقائيًا
try:
    system = platform.system().lower()
    if "windows" in system:
        os.startfile(fig_path)          # type: ignore[attr-defined]
    elif "darwin" in system:             # macOS
        subprocess.run(["open", fig_path], check=False)
    else:                                # Linux
        subprocess.run(["xdg-open", fig_path], check=False)
except Exception as e:
    print(f"(info) couldn't auto-open image: {e}")
