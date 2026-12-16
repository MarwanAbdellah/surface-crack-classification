"""Figures from saved results: confusion matrices, ROC/PR curves, ResNet18 mistakes."""
from pathlib import Path

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"; OUT.mkdir(exist_ok=True)
te = pd.read_csv(ROOT / "data" / "splits" / "test.csv")
y = (te["class"] == "Cracked").to_numpy().astype(int)
names = {"ffnn": "FFNN", "rnn": "RNN", "cnn": "CNN", "resnet": "ResNet18"}
P = {m: np.load(ROOT / "results" / f"crack_{m}_under_2to1_test_probs.npy") for m in names}

fig, ax = plt.subplots(1, 4, figsize=(14, 3.4))
for a, (m, n) in zip(ax, names.items()):
    cm = confusion_matrix(y, P[m] >= 0.5); pct = cm / cm.sum(1, keepdims=True)
    a.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            a.text(j, i, f"{cm[i, j]}\n{100*pct[i, j]:.0f}%", ha="center", va="center", color="white" if pct[i, j] > .5 else "black")
    a.set_xticks([0, 1], ["Non Cracked", "Cracked"]); a.set_yticks([0, 1], ["Non Cracked", "Cracked"]); a.set_title(n)
    a.set_xlabel("predicted"); a.set_ylabel("true") if m == "ffnn" else None
plt.tight_layout(); plt.savefig(OUT / "crack_confusion.png", dpi=110); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for m, n in names.items():
    f, t, _ = roc_curve(y, P[m]); ax[0].plot(f, t, label=n)
    p, r, _ = precision_recall_curve(y, P[m]); ax[1].plot(r, p, label=n)
ax[0].plot([0, 1], [0, 1], "k:"); ax[0].set(title="ROC (test)", xlabel="false positive rate", ylabel="recall")
ax[1].set(title="Precision-recall (test, Cracked)", xlabel="recall", ylabel="precision"); ax[0].legend(); plt.tight_layout()
plt.savefig(OUT / "crack_roc_pr.png", dpi=110); plt.close()

wrong = np.where((P["resnet"] >= 0.5).astype(int) != y)[0]
rng = np.random.default_rng(0); pick = rng.choice(wrong, 16, replace=False)
fig, ax = plt.subplots(2, 8, figsize=(16, 4.4))
for a, i in zip(ax.flat, pick):
    a.imshow(Image.open(ROOT / te.path[i]).convert("L"), cmap="gray"); a.axis("off")
    a.set_title(f"true {'Crack' if y[i] else 'No crack'}\np={P['resnet'][i]:.2f}", fontsize=8)
plt.suptitle("ResNet18 test mistakes (random 16 of %d)" % len(wrong)); plt.tight_layout(); plt.savefig(OUT / "crack_resnet_mistakes.png", dpi=100); plt.close()
