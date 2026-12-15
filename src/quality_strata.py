# -*- coding: utf-8 -*-
"""Analisis berlapis menurut kualitas citra NIST, tanpa komputasi GPU baru.

Skor sudah tersimpan di desc2_fold*.json. Yang belum dimanfaatkan adalah
metadata kualitas NIST pada setiap citra, yaitu skala 0 sampai 4. Dengan
mengelompokkan pasangan uji menurut kualitas citra terburuk di antara kedua
sisinya, dapat dijawab pertanyaan yang akan ditanyakan penguji: apakah model
tetap bekerja pada citra berkualitas rendah, atau keunggulannya hanya berasal
dari citra bersih.

Biaya: nol. Seluruh angka berasal dari berkas skor yang sudah ada.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from metrics import metrics_from_distances

P = Path("E:/datasets/fingerprint/processed")
ROOT = Path("E:/datasets/fingerprint/minexiii")


def quality_map():
    """Kembalikan peta nama citra ke skor kualitas NIST."""
    import minex_loader as ml
    idx = ml.build_index(ROOT)
    return {im.name: int(im.quality) for im in idx["images"]}


def bucket(q: int) -> str:
    if q <= 1:
        return "rendah (0-1)"
    if q == 2:
        return "sedang (2)"
    return "tinggi (3-4)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="desc2")
    ap.add_argument("--baseline", default="bfair")
    ap.add_argument("--impostor-limit", type=int, default=800)
    ap.add_argument("--out", default=str(P / "quality_strata.json"))
    args = ap.parse_args()

    q = quality_map()
    splits = json.loads((P / "splits_clean.json").read_text())

    # kumpulkan per stratum: pasangan, label, skor model, skor baseline
    strata: dict[str, dict[str, list]] = {}

    for f in range(5):
        sp = [x for x in splits if x["fold"] == f][0]
        dm = P / f"{args.model}_fold{f}.json"
        db = P / f"{args.baseline}_fold{f}.json"
        if not dm.exists() or not db.exists():
            continue
        sm = json.loads(dm.read_text())["scores"]
        sb = json.loads(db.read_text())["scores"]

        pairs = [(a, b, int(y)) for a, b, y in sp["genuine_test"]]
        pairs += [(a, b, int(y)) for a, b, y in sp["impostor_test"][: args.impostor_limit]]
        n = min(len(pairs), len(sm), len(sb))

        for (a, b, y), m_, b_ in zip(pairs[:n], sm[:n], sb[:n]):
            if a not in q or b not in q:
                continue
            # kualitas pasangan ditentukan sisi terlemah
            k = bucket(min(q[a], q[b]))
            d = strata.setdefault(k, {"m": [], "b": [], "y": []})
            d["m"].append(float(m_))
            d["b"].append(float(b_))
            d["y"].append(y)

    print("=" * 78)
    print("AKURASI MENURUT KUALITAS CITRA NIST (tanpa komputasi baru)")
    print("=" * 78)
    print(f"{'stratum':<16}{'pasangan':>10}{'genuine':>9}{'model':>10}{'baseline':>11}{'selisih':>10}")
    print("-" * 78)

    out = {}
    for k in ["rendah (0-1)", "sedang (2)", "tinggi (3-4)"]:
        if k not in strata or not strata[k]["y"]:
            continue
        d = strata[k]
        y = np.array(d["y"])
        if y.sum() == 0 or (y == 0).sum() == 0:
            print(f"{k:<16}{len(y):>10}{int(y.sum()):>9}  (kelas tidak lengkap, dilewati)")
            continue
        rm = metrics_from_distances(-np.array(d["m"]), y)
        rb = metrics_from_distances(-np.array(d["b"]), y)
        e_m, e_b = rm["eer"] * 100, rb["eer"] * 100
        out[k] = {"n_pairs": int(len(y)), "n_genuine": int(y.sum()),
                  "model_eer": float(e_m), "baseline_eer": float(e_b),
                  "model_auc": float(rm["roc_auc"]), "baseline_auc": float(rb["roc_auc"])}
        print(f"{k:<16}{len(y):>10}{int(y.sum()):>9}{e_m:>9.2f}%{e_b:>10.2f}%{e_m-e_b:>+9.2f}")

    print("-" * 78)
    if out:
        worst = max(out.items(), key=lambda kv: kv[1]["model_eer"])
        print(f"stratum terburuk untuk model: {worst[0]} pada {worst[1]['model_eer']:.2f}%")
        wins = sum(1 for v in out.values() if v["model_eer"] < v["baseline_eer"])
        print(f"model mengalahkan baseline pada {wins}/{len(out)} stratum")
        if wins == len(out):
            print("PUTUSAN: keunggulan tidak bergantung pada kualitas citra")
        else:
            print("PUTUSAN: ada stratum di mana model tidak unggul, laporkan apa adanya")

    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDisimpan: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
