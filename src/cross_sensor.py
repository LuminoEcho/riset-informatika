# -*- coding: utf-8 -*-
"""Uji generalisasi lintas sensor: model dilatih pada MINEX, diuji pada FVC.

Klaim "model bekerja" pada satu korpus tidak berarti model bekerja pada sensor
lain. Uji ini memakai model yang dilatih HANYA pada MINEX III, lalu diterapkan
tanpa penyesuaian apa pun pada basis data FVC yang sensornya berbeda. Yang
dibandingkan adalah model terhadap baseline geometri pada data yang sama,
sehingga yang diukur adalah keunggulan relatif, bukan angka mutlak.

Model tidak pernah melihat satu pun citra FVC, jadi ini uji zero-shot yang
sesungguhnya.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from metrics import metrics_from_distances
from mine_minutiae_pairs_v2 import load_minutiae
from train_descriptor_v2 import (P, PatchNet, score_pair, take_patch, train)

FVC = Path("E:/datasets/fingerprint/fvc_extracted")

# db1 = optical, db2 = capacitive, db3 = optical (different), db4 = synthetic
SENSOR = {
    "fvc2000_db1b": "optik", "fvc2000_db2b": "kapasitif",
    "fvc2000_db3b": "optik", "fvc2000_db4b": "sintetis",
    "fvc2002_db1b": "optik", "fvc2002_db2b": "kapasitif",
    "fvc2002_db3b": "optik", "fvc2002_db4b": "sintetis",
    "fvc2004_db1b": "optik", "fvc2004_db2b": "optik",
    "fvc2004_db3b": "optik", "fvc2004_db4b": "sintetis",
}


IMG_LOOKUP: dict[str, np.ndarray] = {}


def load_fvc(db: str):
    """Muat seluruh citra FVC satu basis data, kembalikan (nama, gambar, subjek)."""
    import cv2
    d = FVC / db
    out = []
    for p in sorted(d.glob("*.tif")):
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
        subj = p.stem.split("_")[0]
        out.append((p.stem, img, subj))
    return out


def extract(img):
    """Ekstrak minutiae (x, y, theta) dari satu citra."""
    import pyfing as pf
    try:
        ms = pf.Leader().run(img)
    except Exception:
        return np.zeros((0, 3), np.float32)
    rows = []
    for m in ms:
        if hasattr(m, "x"):
            rows.append((float(m.x), float(m.y), float(m.direction)))
    return np.asarray(rows, np.float32) if rows else np.zeros((0, 3), np.float32)


def _extract_bytes(payload):
    """Versi untuk proses pekerja: terima byte mentah, kembalikan minutiae."""
    raw, shape = payload
    img = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
    return extract(img)


def geometry_score(pa, pb, max_dist=16.0, c=8.0, cap=2000):
    """Baseline geometri: transformasi kaku terbaik, inlier 1-ke-1, tanpa pengenal."""
    na, nb = len(pa), len(pb)
    if na < 4 or nb < 4:
        return 0.0
    pairs = [(i, j) for i in range(na) for j in range(nb)]
    if len(pairs) > cap:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(pairs), cap, replace=False)
        pairs = [pairs[k] for k in idx]
    best = 0.0
    for i, j in pairs:
        dth = float(pb[j, 2] - pa[i, 2])
        cc, ss = np.cos(dth), np.sin(dth)
        rel = pa[:, :2] - pa[i, :2]
        moved = np.column_stack([rel[:, 0] * cc + rel[:, 1] * ss,
                                 -rel[:, 0] * ss + rel[:, 1] * cc]) + pb[j, :2]
        d = np.hypot(pb[None, :, 0] - moved[:, None, 0], pb[None, :, 1] - moved[:, None, 1])
        ang = np.abs(((pb[None, :, 2] - (pa[:, None, 2] + dth) + np.pi) % (2 * np.pi)) - np.pi)
        ok = (d < max_dist) & (ang < np.radians(30.0))
        if ok.sum() < 4:
            continue
        cost = np.where(ok, d, 1e6)
        ri, ci = linear_sum_assignment(cost)
        n = sum(1 for a_, b_ in zip(ri, ci) if cost[a_, b_] < 1e6)
        best = max(best, n / (min(na, nb) + c))
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dbs", default="fvc2002_db1b,fvc2002_db3b,fvc2002_db2b")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--impostor-pairs", type=int, default=800)
    ap.add_argument("--out", default=str(P / "cross_sensor.json"))
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v2 = P / "minutiae_cache_v2.json"
    ms = load_minutiae(v2 if v2.exists() else (P / "minutiae_cache.json"))

    # latih model MINEX sekali, pakai lipatan 0
    mp = json.loads((P / "mp2_fold0.json").read_text())
    print("melatih model MINEX ...", flush=True)
    model = PatchNet(24, 64).to(dev)
    train(model, mp["positives"], ms, dev, args.epochs, 2e-3, 128, 42)
    model.eval()

    print()
    print("=" * 74)
    print("GENERALISASI LINTAS SENSOR: dilatih pada MINEX, diuji pada FVC")
    print("=" * 74)

    results = {}
    for db in args.dbs.split(","):
        db = db.strip()
        if not (FVC / db).exists():
            print(f"{db}: tidak ada, dilewati")
            continue
        imgs = load_fvc(db)
        if not imgs:
            print(f"{db}: tidak ada citra, dilewati")
            continue

        # kelompokkan per subjek: genuine = pasangan dalam subjek, impostor = antar subjek
        by_sub: dict[str, list] = {}
        for name, img, subj in imgs:
            by_sub.setdefault(subj, []).append((name, img))

        IMG_LOOKUP.clear()
        IMG_LOOKUP.update({n: i for n, i, _ in imgs})

        # ekstrak minutiae sekali per citra
        feats = {}
        for name, img in [(n, i) for s in by_sub.values() for n, i in s]:
            feats[name] = extract(img)

        rng = np.random.default_rng(0)
        gen, imp = [], []
        subs = sorted(by_sub)
        for s in subs:
            ns = [n for n, _ in by_sub[s]]
            for i in range(len(ns)):
                for j in range(i + 1, len(ns)):
                    gen.append((ns[i], ns[j]))
        for i in range(len(subs)):
            for j in range(i + 1, len(subs)):
                for n1, _ in by_sub[subs[i]][:2]:
                    for n2, _ in by_sub[subs[j]][:2]:
                        imp.append((n1, n2))
        rng.shuffle(imp)
        imp = imp[: args.impostor_pairs]

        pairs = [(a, b, 1) for a, b in gen] + [(a, b, 0) for a, b in imp]
        labels = np.array([y for _, _, y in pairs])

        # embedding model
        emb = {}
        for name, f in feats.items():
            if len(f) == 0:
                emb[name] = (torch.zeros((0, 64), device=dev), np.zeros((0, 2)), np.zeros(0))
                continue
            img = IMG_LOOKUP[name]
            batch, keep = [], []
            for k, (x, y, th) in enumerate(f):
                pa = take_patch(img, x, y, th)
                if pa is None:
                    continue
                batch.append(torch.from_numpy(pa).float().div_(255.0).unsqueeze(0))
                keep.append(k)
            if not batch:
                emb[name] = (torch.zeros((0, 64), device=dev), np.zeros((0, 2)), np.zeros(0))
                continue
            e = model(torch.stack(batch).to(dev))
            emb[name] = (e, f[keep][:, :2], f[keep][:, 2])

        sc_model, sc_geom = [], []
        for a, b, _ in pairs:
            ea, pa, ta = emb[a]
            eb, pb, tb = emb[b]
            sc_model.append(score_pair(ea, pa, ta, eb, pb, tb))
            sc_geom.append(geometry_score(feats[a], feats[b]))

        rm = metrics_from_distances(-np.asarray(sc_model), labels)
        rg = metrics_from_distances(-np.asarray(sc_geom), labels)
        results[db] = {
            "sensor": SENSOR.get(db, "?"),
            "model_eer": float(rm["eer"] * 100), "model_auc": float(rm["roc_auc"]),
            "geom_eer": float(rg["eer"] * 100), "geom_auc": float(rg["roc_auc"]),
            "n_genuine": int(labels.sum()), "n_impostor": int((labels == 0).sum()),
        }
        print(f"\n{db} ({SENSOR.get(db,'?')}): {int(labels.sum())} genuine, "
              f"{int((labels==0).sum())} impostor")
        print(f"  model    EER {rm['eer']*100:6.2f}%  AUC {rm['roc_auc']:.4f}")
        print(f"  geometri EER {rg['eer']*100:6.2f}%  AUC {rg['roc_auc']:.4f}")

    print()
    print("=" * 74)
    print(f"{'basis data':<18}{'sensor':<12}{'model':>9}{'geometri':>11}{'selisih':>10}")
    print("-" * 74)
    wins = 0
    for db, r in results.items():
        d = r["model_eer"] - r["geom_eer"]
        wins += d < 0
        print(f"{db:<18}{r['sensor']:<12}{r['model_eer']:>8.2f}%{r['geom_eer']:>10.2f}%{d:>+9.2f}")
    print("-" * 74)
    print(f"model lebih baik pada {wins}/{len(results)} basis data FVC")

    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nDisimpan: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
