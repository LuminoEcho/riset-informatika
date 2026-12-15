"""Diagram kiosk dan alur enam langkah, digambar dengan matplotlib.

Isi mengikuti rancangan di Paper UAS bagian 3.1: ESP32 WROOM-32 sebagai pusat,
modul R307, OLED SSD1306, keypad 4x4, dan buzzer, dengan peladen FastAPI.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path("C:/Users/FSOS/Documents/College/RisetInformatika/Repo/docs/figures")
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#0A1E33"
NAVY2 = "#12304F"
BIRU = "#2E5C8A"
EMAS = "#C9A227"
HIJAU = "#2E7D5B"
ABU = "#5A636B"
HITAM = "#141F2A"

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": HITAM})


def kotak(ax, x, y, w, h, judul, isi, warna=NAVY2, isi_warna=None, tebal=1.8,
          judul_size=12, isi_size=9.4, tengah=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.02",
                                linewidth=tebal, edgecolor=warna,
                                facecolor=isi_warna or "white"))
    ty = y + h - 0.062
    ax.text(x + w / 2, ty, judul, ha="center", va="top", fontsize=judul_size,
            fontweight="bold", color=warna)
    if isi:
        ax.text(x + w / 2, ty - 0.085, isi, ha="center", va="top",
                fontsize=isi_size, color=HITAM, linespacing=1.55)


def panah(ax, x1, y1, x2, y2, warna=ABU, gaya="-|>", lw=1.9):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=gaya,
                                 mutation_scale=17, linewidth=lw, color=warna,
                                 shrinkA=2, shrinkB=2))


# ===================================================== 1. susunan kiosk
fig, ax = plt.subplots(figsize=(11.2, 6.2), dpi=220)
ax.set_xlim(0, 1)
ax.set_ylim(-0.10, 1)
ax.axis("off")

# pusat
kotak(ax, 0.355, 0.325, 0.29, 0.35, "ESP32 WROOM-32",
      "Pengendali sesi\nWi-Fi 2,4 GHz", NAVY, isi_warna="#EFF3F7",
      judul_size=14, isi_size=10.2)

# kiri atas: R307
kotak(ax, 0.028, 0.615, 0.285, 0.315, "Modul GROW R307",
      "Optik 500 DPI, UART\nPencocokan 1:1 onboard\n1.000 template", EMAS)
panah(ax, 0.313, 0.700, 0.352, 0.700, EMAS)          # R307 masuk

# kiri bawah: keypad
kotak(ax, 0.028, 0.055, 0.285, 0.315, "Keypad matriks 4x4",
      "Memasukkan\nnomor induk", EMAS)
panah(ax, 0.313, 0.278, 0.352, 0.360, EMAS)          # keypad masuk

# kanan atas: OLED
kotak(ax, 0.687, 0.615, 0.285, 0.315, "OLED SSD1306",
      "128 x 64 piksel\nInstruksi enam langkah", EMAS)
panah(ax, 0.648, 0.700, 0.687, 0.700, EMAS)          # OLED keluar

# kanan bawah: buzzer
kotak(ax, 0.687, 0.055, 0.285, 0.315, "Buzzer",
      "Umpan balik\nberhasil atau gagal", EMAS)
panah(ax, 0.648, 0.360, 0.687, 0.278, EMAS)          # buzzer keluar

# peladen di bawah
kotak(ax, 0.295, -0.085, 0.41, 0.235, "Peladen FastAPI",
      "Basis data dan berkas PDF\nJaringan lokal", BIRU, isi_warna="#F4F7FA",
      judul_size=12.5, isi_size=9.6)
panah(ax, 0.50, 0.322, 0.50, 0.152, BIRU, gaya="<|-|>")

ax.text(0.985, 0.965, "Kiosk berdiri sendiri", ha="right", va="top",
        fontsize=10.5, color=ABU, style="italic")
ax.text(0.5, 0.945, "Verifikasi tetap jalan tanpa peladen", ha="center",
        va="top", fontsize=10, color=EMAS, style="italic", fontweight="bold")

fig.tight_layout(pad=0.1)
fig.savefig(OUT / "kiosk.png", facecolor="white")
plt.close(fig)

# ===================================================== 2. enam langkah
fig, ax = plt.subplots(figsize=(6.4, 8.4), dpi=220)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

langkah = [
    ("1", "Kiosk siaga", "Layar meminta menempelkan jari"),
    ("2", "Nomor induk dimasukkan", "Keypad 4x4, empat digit"),
    ("3", "Template diambil", "Nomor induk dipetakan ke ID template"),
    ("4", "Jari ditempelkan", "R307 mencocokkan satu lawan satu"),
    ("5", "Keputusan", "Cocok: lanjut. Gagal tiga kali: kunci lima menit"),
    ("6", "Catatan tersimpan", "Peladen mencatat, PDF diterbitkan"),
]

y = 0.905
for i, (n, judul, isi) in enumerate(langkah):
    gagal = (n == "5")
    warna = EMAS if gagal else NAVY2
    ax.add_patch(FancyBboxPatch((0.055, y - 0.098), 0.89, 0.098,
                                boxstyle="round,pad=0.006,rounding_size=0.015",
                                linewidth=1.7, edgecolor=warna, facecolor="white"))
    ax.add_patch(plt.Circle((0.038, y - 0.049), 0.028, color=warna, zorder=5))
    ax.text(0.038, y - 0.050, n, ha="center", va="center", fontsize=12,
            fontweight="bold", color="white", zorder=6)
    ax.text(0.115, y - 0.030, judul, ha="left", va="center", fontsize=11.6,
            fontweight="bold", color=warna)
    ax.text(0.115, y - 0.068, isi, ha="left", va="center", fontsize=8.8,
            color=ABU)
    if i < len(langkah) - 1:
        panah(ax, 0.50, y - 0.104, 0.50, y - 0.145, ABU, lw=1.6)
    y -= 0.153

fig.tight_layout(pad=0.1)
fig.savefig(OUT / "alur_kiosk.png", facecolor="white")
plt.close(fig)

for f in ["kiosk.png", "alur_kiosk.png"]:
    p = OUT / f
    print(f"  {f}: {p.stat().st_size // 1024} KB")
