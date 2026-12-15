# -*- coding: utf-8 -*-
"""Uji fusi tanpa parameter: apakah penggabungan mengalahkan minutiae saja.

Aturan fusi yang dipakai sengaja TIDAK memiliki bobot yang dilatih, karena
bobot yang dipilih pada data uji adalah kebocoran dan tidak sah dilaporkan.
Fusi tanpa parameter berarti tidak ada yang dapat dioptimalkan pada data uji,
sehingga hasilnya sah.

Tiga aturan diuji:
  1. Jumlah z-score dengan bobot sama.
  2. Jumlah peringkat dengan bobot sama.
  3. Perkalian peringkat (setara aturan minimum).

Skor berorientasi: makin besar makin mirip.
"""
import json

import numpy as np

P = "E:/datasets/fingerprint/processed/"
m = json.load(open(P + "scores_minutiae.json"))
c = json.load(open(P + "scores_clean.json"))
cf = [f for f in c["folds"] if f["fold"] == 0][0]

lab_m = np.array(m["labels"])
sc_m = np.array(m["scores"], dtype=float)
lab_c = np.array(cf["labels"])
dist_c = np.array(cf["distances"], dtype=float)

# samakan himpunan pasangan: genuine semua, impostor sebanyak baseline
gen_c = dist_c[lab_c == 1]
imp_c = dist_c[lab_c == 0][: m["n_impostor"]]
sim_c = np.concatenate([gen_c, imp_c])
lab = np.concatenate([np.ones(len(gen_c)), np.zeros(len(imp_c))])
sim_m = sc_m

assert len(sim_c) == len(sim_m), (len(sim_c), len(sim_m))
assert (lab == lab_m).all(), "label tidak sinkron"


def det_metrics(scores, labels):
    """Kembalikan EER, AUC, dan FNMR pada FMR 1 persen. Skor besar = mirip."""
    g = scores[labels == 1]
    i = scores[labels == 0]
    alls = np.concatenate([g, i])
    ths = np.linspace(alls.min(), alls.max(), 4000)
    fmr = np.array([(i >= t).mean() for t in ths])
    fnmr = np.array([(g < t).mean() for t in ths])

    d = fmr - fnmr
    k = np.where(np.diff(np.sign(d)) != 0)[0]
    if len(k):
        k0 = k[0]
        t = d[k0] / (d[k0] - d[k0 + 1])
        eer = fmr[k0] + t * (fmr[k0 + 1] - fmr[k0])
    else:
        k0 = int(np.argmin(np.abs(d)))
        eer = (fmr[k0] + fnmr[k0]) / 2

    j = int(np.argmin(np.abs(fmr - 0.01)))
    fnmr1 = float(fnmr[j])

    gt = (g[:, None] > i[None, :]).mean()
    eq = (g[:, None] == i[None, :]).mean()
    return float(eer), float(gt + 0.5 * eq), fnmr1


def z(x):
    return (x - x.mean()) / (x.std() + 1e-12)


def rank01(x):
    from scipy.stats import rankdata
    return (rankdata(x) - 1) / (len(x) - 1)


print("=" * 70)
print("KINERJA METODE TUNGGAL (himpunan pasangan identik)")
print("=" * 70)
print(f"{'metode':<24}{'EER':>9}{'AUC':>10}{'FNMR@1%':>10}")
print("-" * 70)
rows = {}
for name, s in [("minutiae (bawaan)", sim_m), ("CNN aligned 224", sim_c)]:
    e, a, f = det_metrics(s, lab)
    rows[name] = (e, a, f)
    print(f"{name:<24}{e*100:>8.2f}%{a:>10.4f}{f*100:>9.2f}%")

print()
print("=" * 70)
print("FUSI TANPA PARAMETER (tidak ada bobot yang dipilih pada data uji)")
print("=" * 70)
print(f"{'aturan fusi':<24}{'EER':>9}{'AUC':>10}{'FNMR@1%':>10}")
print("-" * 70)

zm, zc = z(sim_m), z(sim_c)
rm, rc = rank01(sim_m), rank01(sim_c)

tests = {
    "z-score, bobot sama": zm + zc,
    "peringkat, bobot sama": rm + rc,
    "z-score, maks": np.maximum(zm, zc),
    "peringkat, maks": np.maximum(rm, rc),
    "z-score, min": np.minimum(zm, zc),
}
for name, s in tests.items():
    e, a, f = det_metrics(s, lab)
    print(f"{name:<24}{e*100:>8.2f}%{a:>10.4f}{f*100:>9.2f}%")

print()
base_eer, base_auc, base_f = rows["minutiae (bawaan)"]
print("=" * 70)
print("KESIMPULAN")
print("=" * 70)
print(f"target untuk dikalahkan: EER {base_eer*100:.2f}%, AUC {base_auc:.4f}")
best_name, best_eer = None, 9.0
for name, s in tests.items():
    e, a, f = det_metrics(s, lab)
    if e < best_eer:
        best_eer, best_name = e, name
print(f"fusi terbaik: {best_name} dengan EER {best_eer*100:.2f}%")
if best_eer < base_eer:
    print(f"-> MENANG {((base_eer - best_eer) * 100):.2f} poin terhadap bawaan")
else:
    print("-> TIDAK menang. Fusi tanpa parameter tidak mengalahkan bawaan.")
print()
print("CATATAN: fusi menang hanya jika kalahnya konsisten pada lipatan lain.")
print("Uji ini baru satu lipatan dan belum cukup untuk klaim akhir.")
