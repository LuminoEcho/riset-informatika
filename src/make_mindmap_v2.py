"""Research mind map v2: kanvas 16:9 dengan huruf jauh lebih besar.

Versi pertama memakai kanvas 12,4 x 7,4 inci dengan huruf 7,9 sampai 11,2 pt.
Saat gambar dipaskan ke slide 1920 px, hurufnya menyusut menjadi sekitar 5 pt
efektif dan tidak terbaca dari baris belakang. Versi ini memakai kanvas 16:9
dengan huruf 12,3 sampai 15,5 pt, sehingga perbandingan huruf terhadap gambar
naik hampir dua kali dan teks tetap terbaca setelah dipasang di slide.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path("C:/Users/FSOS/Documents/College/RisetInformatika/Repo/docs/figures")
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#0A1E33"
NAVY2 = "#12304F"
BIRU = "#2E5C8A"
EMAS = "#C9A227"
EMAS_T = "#E3C46A"
ABU = "#5A636B"
HIJAU = "#2E7D5B"
TINTA = "#16232F"

plt.rcParams.update({"font.family": "DejaVu Sans"})

# Kanvas 16:9 supaya tidak menyisakan ruang saat dipasang di slide.
fig, ax = plt.subplots(figsize=(13.4, 7.0), dpi=200)
ax.set_xlim(-1.34, 1.34)
ax.set_ylim(-0.70, 0.70)
ax.axis("off")
fig.patch.set_facecolor("white")

CX, CY = 0.0, 0.0

ISI = [
    ("METODE", ["Minutiae, patch 64x64", "Selaras di luar jaringan",
                "Descriptor 157 ribu"], EMAS),
    ("EVALUASI", ["FMR, FNMR, EER", "ROC-AUC lima lipatan",
                  "Uji permutasi"], HIJAU),
    ("LUARAN", ["Catatan kehadiran", "Dapat diaudit ulang",
                "Bukti fisik kehadiran"], NAVY2),
    ("PERANGKAT", ["ESP32 WROOM-32", "Modul R307 500 DPI",
                   "OLED, keypad, buzzer"], BIRU),
    ("DATA", ["MINEX III NIST", "797 citra, 50 subjek",
              "397 pasangan genuine"], BIRU),
]

RADIUS_X, RADIUS_Y = 1.055, 0.470
BW, BH = 0.425, 0.250          # kotak ranting
# Kotak pusat diukur dari lebar teks: judul 14,2 pt butuh 0,734 satuan,
# jadi 0,82 memberi margin 0,04 di tiap sisi. Ranting didorong keluar.
CW, CH = 0.820, 0.235


def tepi(cx, cy, hw, hh, ux, uy):
    """Titik potong garis berarah (ux, uy) dengan tepi kotak bersudut."""
    sx = hw / abs(ux) if ux else float("inf")
    sy = hh / abs(uy) if uy else float("inf")
    t = min(sx, sy)
    return cx + ux * t, cy + uy * t


# cincin dekoratif tipis
for r, al in ((0.36, 0.09), (0.52, 0.06)):
    ax.add_patch(plt.Circle((CX, CY), r, fill=False, linewidth=1.1,
                            edgecolor=EMAS, alpha=al, zorder=0))

# ---------------- kotak pusat
ax.add_patch(FancyBboxPatch((CX - CW / 2, CY - CH / 2), CW, CH,
                            boxstyle="round,pad=0.005,rounding_size=0.030",
                            linewidth=3.0, edgecolor=EMAS, facecolor=NAVY, zorder=6))
ax.text(CX, CY + 0.062, "VERIFIKASI SIDIK JARI 1:1", ha="center", va="center",
        fontsize=14.2, fontweight="bold", color="white", zorder=7)
ax.text(CX, CY - 0.006, "untuk absensi karyawan", ha="center", va="center",
        fontsize=13.0, color=EMAS_T, zorder=7)
ax.text(CX, CY - 0.062, "kiosk IoT berdiri sendiri", ha="center", va="center",
        fontsize=11.8, color="#A8C2DC", zorder=7)

# ---------------- lima ranting
for k, (judul, butir, warna) in enumerate(ISI):
    th = math.radians(90.0 - k * 72.0)
    bx = RADIUS_X * math.cos(th)
    by = RADIUS_Y * math.sin(th)

    dx, dy = bx - CX, by - CY
    pn = math.hypot(dx, dy) or 1.0
    ux, uy = dx / pn, dy / pn

    tx, ty = tepi(CX, CY, CW / 2 + 0.014, CH / 2 + 0.014, ux, uy)
    sx, sy = tepi(bx, by, BW / 2 + 0.014, BH / 2 + 0.014, -ux, -uy)

    ax.plot([tx, sx], [ty, sy], color=warna, linewidth=3.0, alpha=0.45,
            zorder=1, solid_capstyle="round")

    ax.add_patch(FancyBboxPatch((bx - BW / 2, by - BH / 2), BW, BH,
                                boxstyle="round,pad=0.005,rounding_size=0.026",
                                linewidth=2.4, edgecolor=warna, facecolor="white",
                                zorder=4))
    # kepala berwarna
    ax.add_patch(FancyBboxPatch((bx - BW / 2, by + BH / 2 - 0.064), BW, 0.064,
                                boxstyle="round,pad=0.004,rounding_size=0.024",
                                linewidth=0, facecolor=warna, zorder=5))
    ax.text(bx, by + BH / 2 - 0.032, judul, ha="center", va="center",
            fontsize=13.6, fontweight="bold", color="white", zorder=6)

    for i, b in enumerate(butir):
        ax.text(bx - BW / 2 + 0.028, by + BH / 2 - 0.108 - i * 0.058, b,
                ha="left", va="center", fontsize=12.3, color=TINTA, zorder=6)

    ax.add_patch(plt.Circle((sx, sy), 0.013, color=warna, zorder=6))

ax.text(0.0, -0.665, "Lima ranting riset: perangkat, data, metode, evaluasi, luaran",
        ha="center", va="center", fontsize=12.0, color=ABU, style="italic")

fig.tight_layout(pad=0.12)
fig.savefig(OUT / "mindmap.png", facecolor="white")
plt.close(fig)

from PIL import Image

px_w = Image.open(OUT / "mindmap.png").size[0]
skala = 1778 / px_w
print(f"mindmap.png: {(OUT / 'mindmap.png').stat().st_size // 1024} KB, lebar {px_w} px")
print(f"skala tampil: {skala:.2f}x")
for pt in (12.3, 13.6, 15.5):
    print(f"  {pt} pt menjadi sekitar {pt * skala:.1f} pt di slide 1920")
