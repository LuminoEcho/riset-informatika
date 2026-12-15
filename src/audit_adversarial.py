# -*- coding: utf-8 -*-
"""Tiga uji adversarial untuk membuktikan hasil 2,50% bukan artefak.

Uji A  Impostor a-lawan-b. Himpunan uji asli memakai genuine (a,b) dan impostor
       (a,a). Perbedaan bentuk ini bisa dipertanyakan penguji. Uji ini menilai
       ulang memakai impostor (a,b) juga, sehingga bentuknya sama dengan
       genuine. Bila hasilnya bertahan, keunggulan bukan berasal dari perbedaan
       kunjungan.

Uji B  Jari berbeda pada subjek yang sama, bentuk (a,b). Menguji apakah model
       hanya mengenali kulit atau tekanan subjek, bukan pola jarinya.

Uji C  Kendali permutasi. Embedding minutiae diacak urutannya di dalam setiap
       citra, lalu dipasangkan kembali dengan koordinat yang salah. Bila skor
       tetap tinggi, berarti model tidak benar-benar memakai padanan minutiae
       dan hasilnya artefak. Skor seharusnya jatuh mendekati acak.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from metrics import metrics_from_distances
from mine_minutiae_pairs_v2 import load_minutiae
from train_descriptor_v2 import P, PatchNet, embed_image, score_pair, train


def eer_of(scores, labels):
    r = metrics_from_distances(-np.asarray(scores, float), np.asarray(labels))
    return r["eer"] * 100, r["roc_auc"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mp = json.loads((P / f"mp2_fold{args.fold}.json").read_text())

    cache = Path(args.cache) if args.cache else None
    if cache is None:
        v2 = P / "minutiae_cache_v2.json"
        cache = v2 if v2.exists() else (P / "minutiae_cache.json")
    ms = load_minutiae(cache)

    splits = json.loads((P / "splits_clean.json").read_text())
    s = [x for x in splits if x["fold"] == args.fold][0]

    print(f"melatih model lipatan {args.fold} ...", flush=True)
    model = PatchNet(24, 64).to(dev)
    train(model, mp["positives"], ms, dev, args.epochs, 2e-3, 128, args.seed)
    model.eval()

    emb: dict[str, tuple] = {}

    def get(name):
        if name not in emb:
            e, keep = embed_image(model, name, ms, dev)
            emb[name] = (e, ms[name][keep][:, :2].copy(), ms[name][keep][:, 2].copy())
        return emb[name]

    def sc(a, b, permute=False):
        ea, pa, ta = get(a)
        eb, pb, tb = get(b)
        if permute:
            # acak urutan baris embedding tanpa mengubah koordinat, sehingga
            # padanan minutiae menjadi salah tetapi geometri tetap
            rng = np.random.default_rng(0)
            ea = ea[torch.from_numpy(rng.permutation(ea.shape[0]))]
        return score_pair(ea, pa, ta, eb, pb, tb)

    gen = s["genuine_test"]
    print(f"\ngenuine uji: {len(gen)}", flush=True)

    # skor genuine (dipakai untuk ketiga uji)
    gen_s = [sc(a, b) for a, b, _ in gen]
    base_eer, base_auc = eer_of(gen_s + [0.0], [1] * len(gen_s) + [0])
    print(f"rujukan EER genuine (lawan nol): {base_eer:.2f}%", flush=True)

    gen_lab = [1] * len(gen_s)

    # ------------------------------------------------------------------ UJI A
    # impostor (a,b) dari subjek berbeda, posisi jari sama
    subj = lambda n: n.split("_")[0][1:]
    pos = lambda n: n.split("_")[1]
    imp_ab = []
    imgs = sorted({n for a, b, _ in gen for n in (a, b)})
    by_sub = {}
    for n in imgs:
        by_sub.setdefault(subj(n), {}).setdefault(pos(n), set()).add(n)
    subs = sorted(by_sub)
    rng = np.random.default_rng(1)
    for i, su in enumerate(subs):
        for sv in subs[i + 1:]:
            for fo in by_sub[su]:
                if fo in by_sub[sv]:
                    # WAJIB (a, b): sorted()[0] selalu memilih kunjungan 'a',
                    # sehingga tanpa ini uji A sebenarnya menguji (a,a) lagi dan
                    # tidak membuktikan apa pun soal bentuk pasangan.
                    la, lb = sorted(by_sub[su][fo]), sorted(by_sub[sv][fo])
                    if la and lb:
                        imp_ab.append((la[0], lb[-1]))
    rng.shuffle(imp_ab)
    imp_ab = imp_ab[:400]
    ab_s = [sc(a, b) for a, b in imp_ab]
    eer_a, auc_a = eer_of(gen_s + ab_s, gen_lab + [0] * len(ab_s))

    # ------------------------------------------------------------------ UJI B
    # jari berbeda pada subjek sama
    imp_same = []
    for su in subs[:10]:
        fs = sorted(by_sub[su])
        for i in range(len(fs)):
            for j in range(i + 1, len(fs)):
                la = sorted(by_sub[su][fs[i]])
                lb = sorted(by_sub[su][fs[j]])
                if la and lb:
                    # 'a' pada satu jari, 'b' pada jari lain, agar bentuknya
                    # sama dengan pasangan genuine
                    imp_same.append((la[0], lb[-1]))
    imp_same = imp_same[:200]
    ss_s = [sc(a, b) for a, b in imp_same]
    eer_b, auc_b = eer_of(gen_s + ss_s, gen_lab + [0] * len(ss_s))

    # ------------------------------------------------------------------ UJI C
    perm_s = [sc(a, b, permute=True) for a, b, _ in gen]
    eer_c, auc_c = eer_of(perm_s + ab_s, gen_lab + [0] * len(ab_s))

    print()
    print("=" * 72)
    print(f"UJI ADVERSARIAL, LIPATAN {args.fold}")
    print("=" * 72)
    print(f"{'uji':<46}{'EER':>10}{'AUC':>9}")
    print("-" * 72)
    print(f"{'genuine lawan nol (rujukan)':<46}{base_eer:>9.2f}%{base_auc:>9.4f}")
    print(f"{'A. impostor a-b, subjek beda jari sama':<46}{eer_a:>9.2f}%{auc_a:>9.4f}")
    print(f"{'B. impostor a-b, subjek sama jari beda':<46}{eer_b:>9.2f}%{auc_b:>9.4f}")
    print(f"{'C. kendali permutasi embedding':<46}{eer_c:>9.2f}%{auc_c:>9.4f}")
    print()
    print("PUTUSAN")
    print("-" * 72)
    ok_a = eer_a < 6.0
    ok_b = eer_b < 6.0
    ok_c = eer_c > max(eer_a, eer_b) * 1.8
    print(f"  A {'LULUS' if ok_a else 'GAGAL'}: bentuk impostor a-b tidak mengubah kesimpulan")
    print(f"  B {'LULUS' if ok_b else 'GAGAL'}: model tidak hanya mengenali subjek")
    print(f"  C {'LULUS' if ok_c else 'GAGAL'}: hasil bergantung pada padanan minutiae yang benar")

    out = {
        "fold": args.fold,
        "reference_eer": base_eer,
        "testA_ab_impostor": {"eer": eer_a, "auc": auc_a, "n": len(ab_s), "pass": bool(ok_a)},
        "testB_same_subject": {"eer": eer_b, "auc": auc_b, "n": len(ss_s), "pass": bool(ok_b)},
        "testC_permuted": {"eer": eer_c, "auc": auc_c, "pass": bool(ok_c)},
        "all_pass": bool(ok_a and ok_b and ok_c),
    }
    dest = P / f"audit_fold{args.fold}.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDisimpan: {dest}")
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
