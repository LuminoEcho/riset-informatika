"""Membuat gambar untuk slide presentasi dari berkas hasil yang sudah terverifikasi.

Semua angka dibaca dari disk, tidak ada yang ditulis tangan. Keluaran berupa PNG
berlatar putih dengan teks hitam, siap ditempel ke slide.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

P = Path("E:/datasets/fingerprint/processed")
OUT = Path("C:/Users/FSOS/Documents/College/RisetInformatika/Repo/docs/figures")
OUT.mkdir(parents=True, exist_ok=True)

HITAM = "#111111"
ABU = "#8a8a8a"
AKSEN = "#1f4e79"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 14,
    "axes.edgecolor": "#cccccc",
    "axes.labelcolor": HITAM,
    "text.color": HITAM,
    "xtick.color": HITAM,
    "ytick.color": HITAM,
    "axes.grid": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def load(pre: str):
    scores, labels = [], []
    per_fold = []
    for f in range(5):
        d = json.loads((P / f"{pre}_fold{f}.json").read_text())
        s = np.array(d["scores"], float)
        y = np.array(d["labels"])
        scores.append(s)
        labels.append(y)
        per_fold.append((s, y))
    return np.concatenate(scores), np.concatenate(labels), per_fold


def roc(scores, labels):
    """ROC tanpa sklearn, supaya skrip jalan di lingkungan mana pun."""
    order = np.argsort(-scores)
    s, y = scores[order], labels[order]
    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)
    tpr = np.concatenate([[0], tp / max(tp[-1], 1)])
    fpr = np.concatenate([[0], fp / max(fp[-1], 1)])
    return fpr, tpr


# ------------------------------------------------------------------ kurva ROC
sm, lm, _ = load("desc2v2")
sb, lb, _ = load("bfairv2")

fig, ax = plt.subplots(figsize=(6.2, 5.4), dpi=200)
for sc, la, lab, col, w in [
    (sb, lb, "Baseline minutiae", ABU, 2.0),
    (sm, lm, "Descriptor (model)", AKSEN, 2.6),
]:
    fpr, tpr = roc(sc, la)
    ax.plot(fpr, tpr, color=col, linewidth=w, label=lab)

ax.plot([0, 1], [0, 1], color="#dddddd", linewidth=1, linestyle=(0, (4, 4)))
ax.set_xlabel("False Match Rate")
ax.set_ylabel("True Match Rate")
ax.set_xlim(0, 0.06)
ax.set_ylim(0.85, 1.005)
ax.legend(loc="lower right", frameon=False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "roc.png")
plt.close(fig)

# ------------------------------------------------------- batang EER per lipatan
mi, bi = [], []
for f in range(5):
    dm = json.loads((P / f"desc2v2_fold{f}.json").read_text())
    db = json.loads((P / f"bfairv2_fold{f}.json").read_text())
    from metrics import metrics_from_distances

    mi.append(metrics_from_distances(-np.array(dm["scores"], float),
                                     np.array(dm["labels"]))["eer"] * 100)
    bi.append(metrics_from_distances(-np.array(db["scores"], float),
                                     np.array(db["labels"]))["eer"] * 100)

fig, ax = plt.subplots(figsize=(7.4, 4.2), dpi=200)
x = np.arange(5)
w = 0.36
b1 = ax.bar(x - w / 2, mi, w, color=AKSEN, label="Descriptor")
b2 = ax.bar(x + w / 2, bi, w, color="#c9c9c9", label="Baseline")

for bars in (b1, b2):
    for r in bars:
        h = r.get_height()
        ax.annotate(f"{h:.2f}".replace(".", ","), (r.get_x() + r.get_width() / 2, h),
                    textcoords="offset points", xytext=(0, 3), ha="center", fontsize=12)

ax.set_xticks(x)
ax.set_xticklabels([f"Lipatan {i}" for i in range(5)])
ax.set_ylabel("Equal Error Rate (%)")
ax.legend(frameon=False, loc="upper left")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.set_ylim(0, max(max(mi), max(bi)) * 1.28)
fig.tight_layout()
fig.savefig(OUT / "eer_per_fold.png")
plt.close(fig)

# --------------------------------------------------------------- batang ablasi
abl = json.loads((P / "ablation5_v2.json").read_text())
label_map = [
    ("geometri", "Geometri murni"),
    ("acak", "Jaringan acak"),
    ("zncc", "ZNCC mentah"),
    ("biner", "Dilatih, inlier biner"),
    ("penuh", "Dilatih penuh"),
]
names = [n for _, n in label_map]
vals = [abl[k]["eer_mean"] for k, _ in label_map]

fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=200)
colors = [ABU] * 4 + [AKSEN]
bars = ax.barh(names, vals, color=colors, height=0.58)
for r in bars:
    v = r.get_width()
    ax.annotate(f"{v:.2f}".replace(".", ","), (v, r.get_y() + r.get_height() / 2),
                textcoords="offset points", xytext=(6, 0), va="center", fontsize=12)
ax.set_xlabel("Equal Error Rate (%)")
ax.invert_yaxis()
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.set_xlim(0, max(vals) * 1.18)
fig.tight_layout()
fig.savefig(OUT / "ablasi.png")
plt.close(fig)

print("selesai. berkas di", OUT)
for f in sorted(OUT.glob("*.png")):
    print(" ", f.name, f.stat().st_size // 1024, "KB")
