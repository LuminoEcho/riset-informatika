"""Dua grafik data untuk deck UTS/UAS: sebaran kualitas NIST dan bagan lima lipatan.

Angka diambil dari HASIL_AKHIR.md dan dataset/README.md, bukan dikarang.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = Path("C:/Users/FSOS/Documents/College/RisetInformatika/Repo/docs/figures")
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#0A1E33"
NAVY2 = "#12304F"
BIRU = "#2E5C8A"
EMAS = "#C9A227"
ABU = "#5A636B"

plt.rcParams.update({"font.family": "DejaVu Sans"})


# ---------------------------------------------- 1. sebaran kualitas NIST
fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=210)
fig.patch.set_facecolor("white")

kualitas = ["0", "1", "2", "3", "4"]
jumlah = [67, 61, 238, 282, 149]
warna = [BIRU, BIRU, EMAS, EMAS, BIRU]

b = ax.bar(kualitas, jumlah, color=warna, width=0.62, zorder=3)
for r, v in zip(b, jumlah):
    ax.text(r.get_x() + r.get_width() / 2, v + 8, str(v), ha="center", va="bottom",
            fontsize=11.5, fontweight="bold", color=NAVY)

ax.set_ylim(0, 330)
ax.set_ylabel("Jumlah citra", fontsize=10.5, color=ABU)
ax.set_xlabel("Skor kualitas NIST (0 terburuk, 4 terbaik)", fontsize=10.5, color=ABU)
ax.grid(axis="y", color="#E4E9EE", linewidth=0.9, zorder=0)
ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
for sp in ("left", "bottom"):
    ax.spines[sp].set_color("#C9D2DA")
ax.tick_params(colors=ABU, labelsize=10)

# anotasi digeser ke kiri bawah supaya tidak menabrak label 282
ax.annotate("mayoritas citra\nberkualitas baik", xy=(2.72, 250), xytext=(0.30, 315),
            fontsize=9.2, color=EMAS, fontweight="bold", ha="left", va="center",
            arrowprops=dict(arrowstyle="-|>", color=EMAS, lw=1.5,
                            connectionstyle="arc3,rad=-0.25"))

fig.tight_layout(pad=0.5)
fig.savefig(OUT / "kualitas_minex.png", facecolor="white")
plt.close(fig)


# ---------------------------------------------- 2. bagan lima lipatan
fig, ax = plt.subplots(figsize=(9.2, 4.4), dpi=210)
fig.patch.set_facecolor("white")
ax.set_xlim(-0.6, 10.6)
ax.set_ylim(-1.25, 5.35)
ax.axis("off")

N_SUBJEK = 50
N_LIPATAN = 5
CELL = 0.152          # lebar satu subjek
X0 = 1.65
BLOCK_H = 0.62

for f in range(N_LIPATAN):
    y = 4.35 - f * 0.94
    # seluruh 50 subjek sebagai deretan sel kecil
    for s in range(N_SUBJEK):
        # lipatan f memakai 10 subjek uji, sisanya latih
        uji = (s // 10) == f
        x = X0 + s * CELL
        ax.add_patch(Rectangle((x, y), CELL * 0.92, BLOCK_H,
                               facecolor=EMAS if uji else "#E7EDF3",
                               edgecolor="white", linewidth=0.7))
    # pemisah blok 10 subjek
    for k in range(1, 5):
        ax.plot([X0 + k * 10 * CELL, X0 + k * 10 * CELL], [y, y + BLOCK_H],
                color="white", linewidth=2.2)

    ax.text(X0 - 0.18, y + BLOCK_H / 2, f"Lipatan {f}", ha="right", va="center",
            fontsize=10.5, fontweight="bold", color=NAVY)
    ax.text(X0 + N_SUBJEK * CELL + 0.18, y + BLOCK_H / 2, "10 uji / 40 latih",
            ha="left", va="center", fontsize=9.2, color=ABU)

# keterangan
ax.add_patch(Rectangle((X0, -0.62), CELL * 0.92, 0.30, facecolor=EMAS,
                       edgecolor="white", linewidth=0.7))
ax.text(X0 + 0.30, -0.47, "subjek uji", ha="left", va="center", fontsize=9.5,
        color=NAVY, fontweight="bold")
ax.add_patch(Rectangle((X0 + 1.35, -0.62), CELL * 0.92, 0.30,
                       facecolor="#E7EDF3", edgecolor="white", linewidth=0.7))
ax.text(X0 + 1.65, -0.47, "subjek latih", ha="left", va="center", fontsize=9.5,
        color=NAVY, fontweight="bold")
ax.text(X0 + 3.05, -0.47, "tiap subjek muncul tepat sekali sebagai data uji",
        ha="left", va="center", fontsize=9.5, color=EMAS, style="italic")

ax.text(X0 - 0.18, 5.02, "50 subjek", ha="right", va="center", fontsize=9.5,
        color=ABU)

fig.tight_layout(pad=0.2)
fig.savefig(OUT / "lipatan_bagi.png", facecolor="white")
plt.close(fig)

for f in ["kualitas_minex.png", "lipatan_bagi.png"]:
    print(f"  {f}: {(OUT / f).stat().st_size // 1024} KB")
