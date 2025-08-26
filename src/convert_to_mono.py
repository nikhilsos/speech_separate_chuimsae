import numpy as np
import soundfile as sf
import torch
import torchaudio
from pathlib import Path

DATA_ROOT = Path('/home/nikhil/source_separation/data')
TARGET_SR = 16000
MIX_DIR = DATA_ROOT / "train" / "mix"
SOURCE_DIRS = [DATA_ROOT / "train" / d for d in ["drum", "drummer_voice", "singer_voice"]]

resampler_cache = {}  # (orig_sr -> Resample)

def to_mono(x):
    return x if x.ndim == 1 else x.mean(axis=1)

def resample_np(x, orig_sr, target_sr):
    if orig_sr == target_sr:
        return x
    if orig_sr not in resampler_cache:
        resampler_cache[orig_sr] = torchaudio.transforms.Resample(orig_sr, target_sr)
    R = resampler_cache[orig_sr]
    xt = torch.from_numpy(x.astype(np.float32)).unsqueeze(0)  # (1, n)
    yt = R(xt)
    return yt.squeeze(0).numpy()

for mix_path in sorted(MIX_DIR.glob("*.wav")):
    mix, sr = sf.read(mix_path)
    mix = to_mono(mix)
    mix = resample_np(mix, sr, TARGET_SR)
    mix_len = len(mix)

    # write mix back
    sf.write(mix_path, mix, TARGET_SR)

    for sdir in SOURCE_DIRS:
        stem_path = sdir / mix_path.name
        if not stem_path.exists():
            continue
        stem, sr_s = sf.read(stem_path)
        stem = to_mono(stem)
        stem = resample_np(stem, sr_s, TARGET_SR)

        diff = mix_len - len(stem)
        if diff > 0:
            stem = np.pad(stem, (0, diff))
        elif diff < 0:
            stem = stem[:mix_len]

        sf.write(stem_path, stem, TARGET_SR)
