# -*- coding: utf-8 -*-
"""Hitung metrik untuk baseline minutiae dan bandingkan dengan CNN pada fold yang sama."""
import json
import numpy as np

P = "E:/datasets/fingerprint/processed/"
d = json.load(open(P + "scores_minutiae.json"))
lab = np.array(d["labels"])
sc = np.array(d["scores"])

# skor minutiae: makin BESAR makin mirip, sedangkan CNN memakai jarak (makin kecil makin mirip)
# samakan orientasi dengan membalik tanda agar FMR/FNMR konsisten (jarak semu)
dist = -sc

genuine = dist[lab == 1]
impostor = dist[lab == 0]


def det(g, i, n=4000):
    alls = np.concatenate([g, i])
    th = np.linspace(alls.min() - 1e-9, alls.max() + 1e-9, n)
    fmr = np.array([(i <= t).mean() for t in th])
    fnmr = np.array([(g > t).mean() for t in th])
    return th, fmr, fnmr


th, fmr, fnmr = det(genuine, impostor)
diff = fmr - fnmr
sc_idx = np.where(np.diff(np.sign(diff)) != 0)[0]
if len(sc_idx):
    k = sc_idx[0]
    t = diff[k] / (diff[k] - diff[k + 1])
    eer = fmr[k] + t * (fmr[k + 1] - fmr[k])
    eer_th = th[k] + t * (th[k + 1] - th[k])
else:
    k = int(np.argmin(np.abs(diff)))
    eer, eer_th = (fmr[k] + fnmr[k]) / 2, th[k]

order = np.argsort(fmr)
auc = float(np.trapezoid(1 - fnmr[order], fmr[order]))


def at(target):
    k = int(np.argmin(np.abs(fmr - target)))
    return float(fnmr[k]), float(fmr[k]), float(-th[k])


f1, f1o, t1 = at(0.01)
f01, f01o, t01 = at(0.001)

# interval kepercayaan bootstrap pada tingkat subjek
split = json.loads(open(P + "splits_clean.json").read())
fold0 = [s for s in split if s["fold"] == 0][0]
subj_g = np.array([a.split("_")[0][1:] for a, b, y in fold0["genuine_test"]])
subj_i = np.array([a.split("_")[0][1:] for a, b, y in fold0["impostor_test"]][: len(impostor)])

rng = np.random.default_rng(42)
subs = np.unique(np.concatenate([subj_g, subj_i]))
eers = []
for _ in range(1000):
    pick = rng.choice(subs, len(subs), replace=True)
    gp = [genuine[subj_g == s] for s in pick if (subj_g == s).any()]
    ip = [impostor[subj_i == s] for s in pick if (subj_i == s).any()]
    if not gp or not ip:
        continue
    t2, f2, n2 = det(np.concatenate(gp), np.concatenate(ip), 600)
    dd = f2 - n2
    kk = np.where(np.diff(np.sign(dd)) != 0)[0]
    if len(kk):
        k0 = kk[0]
        tt = dd[k0] / (dd[k0] - dd[k0 + 1])
        eers.append(f2[k0] + tt * (f2[k0 + 1] - f2[k0]))
ci = (float(np.percentile(eers, 2.5)), float(np.percentile(eers, 97.5))) if eers else None

print("=" * 68)
print("BASELINE MINUTIAE (pyfing Leader), fold 0")
print("=" * 68)
print(f"pasangan genuine {len(genuine)}, impostor {len(impostor)}")
print(f"EER            {eer*100:.2f}%  pada ambang skor {eer_th:.4f} (skor asli {-eer_th:.2f})")
if ci:
    print(f"  CI95 klaster  [{ci[0]*100:.2f}, {ci[1]*100:.2f}]")
print(f"ROC-AUC        {auc:.4f}")
print(f"FNMR@FMR=1%    {f1*100:.2f}%  (FMR teramati {f1o*100:.2f}%, ambang skor {-t1:.2f})")
print(f"FNMR@FMR=0.1%  {f01*100:.2f}%  (FMR teramati {f01o*100:.2f}%, ambang skor {-t01:.2f})")
print()

# CNN pada fold yang sama
c = json.load(open(P + "scores_clean.json"))
cf = [f for f in c["folds"] if f["fold"] == 0][0]
clab = np.array(cf["labels"])
cdist = np.array(cf["distances"])
cg = cdist[clab == 1]
cim = cdist[clab == 0]
cth, cfmr, cfnmr = det(cg, cim)
cd = cfmr - cfnmr
kk = np.where(np.diff(np.sign(cd)) != 0)[0]
if len(kk):
    k0 = kk[0]
    tt = cd[k0] / (cd[k0] - cd[k0 + 1])
    ceer = cfmr[k0] + tt * (cfmr[k0 + 1] - cfmr[k0])
else:
    k0 = int(np.argmin(np.abs(cd)))
    ceer = (cfmr[k0] + cfnmr[k0]) / 2
co = np.argsort(cfmr)
cauc = float(np.trapezoid(1 - cfnmr[co], cfmr[co]))

print("=" * 68)
print("PERBANDINGAN PADA FOLD 0, PASANGAN UJI IDENTIK")
print("=" * 68)
print(f"{'Metode':<26} {'EER':>8} {'ROC-AUC':>9}")
print("-" * 68)
print(f"{'Minutiae pyfing Leader':<26} {eer*100:>7.2f}% {auc:>9.4f}")
print(f"{'CNN Siamese Contrastive':<26} {ceer*100:>7.2f}% {cauc:>9.4f}")
print("-" * 68)
print(f"{'Selisih (CNN - minutiae)':<26} {(ceer-eer)*100:>+7.2f}% {cauc-auc:>+9.4f}")
print()
print("CATATAN: baseline memakai 800 pasangan impostor, CNN memakai 2.880.")
print("Angka EER dibandingkan pada ambang masing-masing; pasangan genuine identik,")
print("pasangan impostor CNN adalah superset dari baseline pada lipatan yang sama.")

out = {
    "method": "minutiae_pyfing_leader",
    "fold": 0,
    "eer": float(eer),
    "eer_ci95": ci,
    "roc_auc": float(auc),
    "fnmr_at_fmr_1pct": f1,
    "fnmr_at_fmr_01pct": f01,
    "n_genuine": int(len(genuine)),
    "n_impostor": int(len(impostor)),
    "median_genuine": float(np.median(genuine)),
    "median_impostor": float(np.median(impostor)),
    "cnn_fold0_eer": float(ceer),
    "cnn_fold0_auc": float(cauc),
    "elapsed_s": d["elapsed_s"],
}
open(P + "report_minutiae.json", "w").write(json.dumps(out, indent=2))
print("Disimpan: report_minutiae.json")
