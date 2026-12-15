#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Pipeline data: prapemrosesan, pembagian subject-independent, pembangkitan pasangan.

Semua keputusan yang memengaruhi hasil ditulis eksplisit di berkas konfigurasi
JSON agar dapat direproduksi dan dilaporkan di naskah.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

import minex_loader as ml

TARGET = 320  # resolusi lebih tinggi: ridge sidik jari butuh detail, 224 terlalu kasar


def preprocess(img: np.ndarray, target: int = TARGET) -> np.ndarray:
    """Normalisasi ukuran dengan menjaga rasio aspek, lalu perataan kontras.

    Citra NIST bervariasi ukurannya (167x191 sampai 571x663). Model konvolusi
    memerlukan ukuran tetap. Padding (bukan peregangan) dipilih agar geometri
    ridge tidak berubah, karena peregangan anisotropik mengubah jarak antar
    ridge dan itu justru merusak informasi yang dipakai pencocokan.
    """
    from PIL import Image

    h, w = img.shape
    scale = target / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    im = Image.fromarray(img).resize((nw, nh), Image.BILINEAR)
    canvas = np.zeros((target, target), dtype=np.uint8)
    top = (target - nh) // 2
    left = (target - nw) // 2
    canvas[top : top + nh, left : left + nw] = np.array(im, dtype=np.uint8)
    return canvas


def degrade_r307(img: np.ndarray) -> np.ndarray:
    """Simulasikan kondisi akuisisi R307 pada citra.

    Dua pembatas nyata modul R307 yang sudah diverifikasi dari manual:
      1. ekspor UART hanya membawa 4 bit per piksel (16 tingkat abu-abu);
      2. buffer citra 256x288, bukan resolusi dataset.
    Fungsi ini menerapkan keduanya secara berurutan agar efeknya terukur.
    Ini SIMULASI, bukan data dari perangkat keras.
    """
    from PIL import Image

    # 1. turunkan ke resolusi buffer R307, menjaga rasio aspek
    h, w = img.shape
    scale = min(256 / h, 288 / w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    small = np.array(Image.fromarray(img).resize((nw, nh), Image.BILINEAR), dtype=np.uint8)
    canvas = np.zeros((256, 288), dtype=np.uint8)
    top = (256 - nh) // 2
    left = (288 - nw) // 2
    canvas[top : top + nh, left : left + nw] = small

    # 2. kuantisasi ke 4 bit (16 tingkat), seperti ekspor UART
    q = (canvas.astype(np.uint16) * 15 // 255).astype(np.uint8) * 17
    return q.astype(np.uint8)


def load_split(root: Path, condition: str) -> dict:
    """Muat semua citra sebagai array, terapkan kondisi bila diminta."""
    idx = ml.build_index(root)
    out = {}
    for im in idx["images"]:
        raw = ml.load_image(root / "img" / im.name, im.width, im.height)
        if condition == "r307":
            raw = degrade_r307(raw)
        out[im.name] = preprocess(raw)
    return {"images": out, "index": idx}


def make_folds(index, n_folds: int, seed: int) -> list[dict]:
    """Bagi subjek ke lipatan, subject-independent.

    Pembagian dilakukan pada tingkat SUBJEK, bukan jari, karena dua jari dari
    orang yang sama berkorelasi (kulit, tekanan, kebiasaan). Membagi per jari
    akan membocorkan identitas ke set uji.
    """
    subjects = sorted({im.subject for im in index["images"]})
    rng = random.Random(seed)
    rng.shuffle(subjects)
    folds = []
    for k in range(n_folds):
        test_subj = set(subjects[k::n_folds])
        train_subj = set(subjects) - test_subj
        folds.append({"fold": k, "test_subjects": sorted(test_subj), "train_subjects": sorted(train_subj)})
    return folds


def balance_pairs(genuine: list, impostor: list, seed: int, ratio: float = 1.0):
    """Seimbangkan pasangan positif dan negatif untuk pelatihan.

    Contrastive loss sangat peka terhadap komposisi batch. Bila pasangan
    negatif mendominasi, gradien didorong menjauhkan semua pasangan dan model
    berhenti memisahkan. Penyeimbangan 1:1 membuat kedua suku loss berbobot
    setara, sesuai rancangan yang dilaporkan di naskah.
    """
    rng = random.Random(seed)
    n_pos = len(genuine)
    n_neg = min(len(impostor), int(round(n_pos * ratio)))
    if len(impostor) > n_neg:
        impostor = rng.sample(impostor, n_neg)
    return genuine, impostor


def pairs_for_subjects(index, subjects: set[str], within: bool, seed: int, limit: int | None = None):
    """Bangkitkan pasangan.

    within=True  -> genuine: dua encounter pada (subjek, jari) yang sama.
    within=False -> impostor: dua citra dari jari berbeda (subjek berbeda).
    """
    rng = random.Random(seed)
    names = [im.name for im in index["images"] if im.subject in subjects]
    by_name = {im.name: im for im in index["images"]}

    if within:
        out = []
        for a, b in index["genuine_pairs"]:
            if by_name[a].subject in subjects:
                out.append((a, b, 1))
        return out

    # impostor: ambil satu citra per (subjek, jari) agar tidak bias
    one_per_finger = {}
    for n in names:
        im = by_name[n]
        one_per_finger.setdefault(im.key, n)
    keys = sorted(one_per_finger)
    out = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = one_per_finger[keys[i]], one_per_finger[keys[j]]
            if by_name[a].subject == by_name[b].subject:
                continue  # jari berbeda orang sama: tetap impostor, tapi dipisah
            out.append((a, b, 0))
    rng.shuffle(out)
    if limit and len(out) > limit:
        out = out[:limit]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="E:/datasets/fingerprint/minexiii")
    ap.add_argument("--out", default="E:/datasets/fingerprint/processed")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--impostor-limit", type=int, default=40000)
    args = ap.parse_args()

    root = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    manifest = {"target_size": TARGET, "folds": args.folds, "seed": args.seed, "conditions": {}}

    for condition in ["clean", "r307"]:
        print(f"\n=== kondisi: {condition} ===")
        data = load_split(root, condition)
        idx = data["index"]
        arrs = data["images"]

        # simpan sebagai satu berkas npz agar pemuatan berikutnya cepat
        names = sorted(arrs)
        stack = np.stack([arrs[n] for n in names])
        np.savez_compressed(out / f"images_{condition}.npz", names=np.array(names), data=stack)
        print(f"  citra: {stack.shape} dtype={stack.dtype}")
        print(f"  nilai unik rata-rata per citra: {np.mean([len(np.unique(a)) for a in stack]):.0f}")

        folds = make_folds(idx, args.folds, args.seed)
        split_out = []
        for f in folds:
            test_subj = set(f["test_subjects"])
            train_subj = set(f["train_subjects"])
            gen_test = pairs_for_subjects(idx, test_subj, True, args.seed)
            imp_test = pairs_for_subjects(idx, test_subj, False, args.seed, args.impostor_limit)
            gen_train, imp_train = balance_pairs(
                pairs_for_subjects(idx, train_subj, True, args.seed),
                pairs_for_subjects(idx, train_subj, False, args.seed, args.impostor_limit),
                args.seed + f["fold"],
            )
            split_out.append(
                {
                    "fold": f["fold"],
                    "test_subjects": f["test_subjects"],
                    "train_subjects": f["train_subjects"],
                    "genuine_train": gen_train,
                    "impostor_train": imp_train,
                    "genuine_test": gen_test,
                    "impostor_test": imp_test,
                }
            )
            print(
                f"  fold {f['fold']}: uji {len(f['test_subjects'])} subjek | "
                f"genuine uji {len(gen_test)}, impostor uji {len(imp_test)}, "
                f"genuine latih {len(gen_train)}, impostor latih {len(imp_train)}"
            )

        # verifikasi tidak ada kebocoran subjek
        all_ok = True
        for f in split_out:
            if set(f["test_subjects"]) & set(f["train_subjects"]):
                all_ok = False
        print(f"  VERIFIKASI subject-independent: {'LOLOS' if all_ok else 'GAGAL'}")
        if not all_ok:
            return 1

        (out / f"splits_{condition}.json").write_text(json.dumps(split_out), encoding="utf-8")
        manifest["conditions"][condition] = {
            "images": int(stack.shape[0]),
            "shape": list(stack.shape[1:]),
            "genuine_test_per_fold": len(split_out[0]["genuine_test"]),
            "impostor_test_per_fold": len(split_out[0]["impostor_test"]),
        }

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSelesai. Berkas di {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
