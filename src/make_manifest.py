#!/usr/bin/env python3
import argparse
import random
from pathlib import Path
from collections import defaultdict
import soundfile as sf
import numpy as np
import torchaudio
import torch

def wav_info(path: Path):
    info = sf.info(str(path))
    return info.samplerate, info.channels, info.frames

def resample_and_pad(audio_path, target_sr):
    data, sr = sf.read(audio_path)
    if sr != target_sr:
        data = torchaudio.functional.resample(torch.tensor(data), sr, target_sr).numpy()
    return data, target_sr

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True,
                    help="dataset root (contains train/)")
    ap.add_argument("--sources", type=str, required=True,
                    help="comma-separated list of source dir names under train/ (e.g., s1,s2,s3)")
    ap.add_argument("--val-pct", type=float, default=10.0,
                    help="validation percentage taken from train (default: 10)")
    ap.add_argument("--seed", type=int, default=1337, help="random seed")
    ap.add_argument("--mix-dir", type=str, default="mix", help="mixture dir name under train/")
    ap.add_argument("--sr", type=int, default=16000, help="expected sample rate (0 to skip check)")
    ap.add_argument("--mono", dest="mono", action="store_true", default=True, help="require mono audio")
    ap.add_argument("--no-mono", dest="mono", action="store_false")
    args = ap.parse_args()

    root = args.root.resolve()
    train_dir = root / "train"
    mix_dir = train_dir / args.mix_dir
    source_dirs = [train_dir / s.strip() for s in args.sources.split(",") if s.strip()]
    if not mix_dir.is_dir():
        raise SystemExit(f"[FATAL] Missing mixture dir: {mix_dir}")
    for sdir in source_dirs:
        if not sdir.is_dir():
            print(f"[WARN] source dir missing: {sdir} (will be ignored if no files are found there)")

    # gather mixes
    mixes = sorted(mix_dir.glob("*.wav"))
    if not mixes:
        raise SystemExit(f"[FATAL] No wavs found in {mix_dir}")
    print(f"[INFO] Found {len(mixes)} mixtures")

    entries = []
    bad = 0
    for mix_path in mixes:
        base = mix_path.stem  # filename without .wav
        # collect stems in the order given by --sources
        stems = []
        for sdir in source_dirs:
            stem = sdir / f"{base}.wav"
            if stem.exists():
                stems.append(stem)

        if not stems:
            print(f"[WARN] No stems found for {mix_path}; skipping")
            continue

        # sanity checks
        try:
            m_sr, m_ch, m_fr = wav_info(mix_path)
            if args.mono and m_ch != 1:
                raise RuntimeError(f"{mix_path.name} channels={m_ch} (expected mono)")
            if args.sr and m_sr != args.sr:
                raise RuntimeError(f"{mix_path.name} sr={m_sr} (expected {args.sr})")
            for s in stems:
                sr, ch, fr = wav_info(s)
                if args.mono and ch != 1:
                    raise RuntimeError(f"{s.name} channels={ch} (expected mono)")
                if args.sr and sr != args.sr:
                    raise RuntimeError(f"{s.name} sr={sr} (expected {args.sr})")
                if abs(fr - m_fr) > 1:
                    raise RuntimeError(f"{s.name} frames={fr} vs mix={m_fr}")
        except Exception as e:
            bad += 1
            print(f"[ERROR] {mix_path.name}: {e}")
            continue

        rel_mix = Path("train") / args.mix_dir / (base + ".wav")
        rel_stems = [Path("train") / s.parent.name / (base + ".wav") for s in stems]
        entries.append((base, rel_mix, rel_stems))

    if bad:
        raise SystemExit(f"[FATAL] {bad} mixture(s) failed validation; fix data and re-run.")

    if not entries:
        raise SystemExit("[FATAL] No valid entries found.")

    # stratify by number of stems
    buckets = defaultdict(list)
    for base, rel_mix, rel_stems in entries:
        buckets[len(rel_stems)].append((base, rel_mix, rel_stems))

    random.seed(args.seed)
    train_rows, dev_rows = [], []
    for k, bucket in buckets.items():
        random.shuffle(bucket)
        n = len(bucket)
        n_dev = max(1, int(round(n * (args.val_pct / 100.0))))
        dev = bucket[:n_dev]
        trn = bucket[n_dev:]
        dev_rows.extend(dev)
        train_rows.extend(trn)
        print(f"[INFO] stems={k}: total={n}, val={len(dev)}, train={len(trn)}")

    # edge case: if any bucket had only 1 item and val_pct->0, we still take 1 into dev due to max(1,…)
    # write CSVs
    def write_csv(path: Path, rows):
        lines = ["uri,mix,sources"]
        for base, rel_mix, rel_stems in sorted(rows, key=lambda r: r[0]):
            lines.append(f"{base},{rel_mix},{';'.join(map(str, rel_stems))}")
        path.write_text("\n".join(lines))
        print(f"[OK] wrote {path} ({len(rows)} rows)")

    train_csv = root / "train.csv"
    dev_csv = root / "validation.csv"
    write_csv(train_csv, train_rows)
    write_csv(dev_csv, dev_rows)

    # minimal database.yml hint
    db_yml = f"""\
Databases:
  MyMixDB: {root}
Protocols:
  MyMixDB:
    Separation:
      myset:
        train:
          - {train_csv.name}
        development:
          - {dev_csv.name}
"""
    hint = root / "database.yml.example"
    hint.write_text(db_yml)
    print(f"[HINT] wrote example {hint} (point PYANNOTE_DATABASE_CONFIG to your actual database.yml)")

if __name__ == "__main__":
    main()
