import csv, random
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import torchaudio

class SeparationDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        csv_path: str | Path,
        root: str | Path,
        target_sr: int = 16000,
        duration: float = 5.0,          # seconds per training sample
        mono: bool = True,
        allow_resample: bool = False,
        deterministic: bool = False,    # True = always start at 0 (e.g., for validation)
        frame_tol: int = 10,            # acceptable frame diff before trim/pad
    ):
        self.csv_path = Path(csv_path)
        self.root = Path(root)
        self.target_sr = target_sr
        self.samples = []
        self.duration = duration
        self.seg_frames = int(round(duration * target_sr))
        self.mono = mono
        self.allow_resample = allow_resample
        self.deterministic = deterministic
        self.frame_tol = frame_tol

        with self.csv_path.open() as f:
            reader = csv.DictReader(f)
            for row in reader:
                mix = self.root / row["mix"]
                stems = [self.root / p for p in row["sources"].split(";") if p]
                self.samples.append((mix, stems))

    def _read(self, path: Path) -> tuple[torch.Tensor, int]:
        # returns (C, T) float32 waveform, sr
        wav, sr = sf.read(str(path), dtype="float32", always_2d=True)  # shape (T, C)
        wav = torch.from_numpy(wav).transpose(0, 1)  # (C, T)
        if self.mono and wav.shape[0] > 1:
            wav = wav.mean(0, keepdim=True)          # (1, T)
        return wav, sr

    def _resample(self, x: torch.Tensor, sr: int) -> torch.Tensor:
        if sr == self.target_sr:
            return x
        if not self.allow_resample:
            raise RuntimeError(f"Found sr={sr}, expected {self.target_sr}. Set allow_resample=True to resample.")
        # Resample each channel
        return torchaudio.functional.resample(x, sr, self.target_sr)

    def _match_length(self, tensors: list[torch.Tensor]) -> list[torch.Tensor]:
        # Trim/pad all tensors to the shortest length within tolerance
        lengths = [t.shape[-1] for t in tensors]
        minL, maxL = min(lengths), max(lengths)
        if maxL - minL <= self.frame_tol:
            target = minL
        else:
            target = minL
        out = []
        for t in tensors:
            T = t.shape[-1]
            if T > target:
                out.append(t[..., :target])
            elif T < target:
                pad = target - T
                out.append(torch.nn.functional.pad(t, (0, pad)))
            else:
                out.append(t)
        return out

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        mix_path, stem_paths = self.samples[idx]

        mix, sr_m = self._read(mix_path)
        stems = []
        srs = [sr_m]

        for sp in stem_paths:
            s, sr = self._read(sp)
            stems.append(s); srs.append(sr)

        # resample if needed
        mix = self._resample(mix, srs[0])
        stems = [self._resample(s, sr) for s, sr in zip(stems, srs[1:])]

        # length align
        tensors = self._match_length([mix, *stems])
        mix = tensors[0]
        stems = tensors[1:]

        # random crop (training) or fixed crop (validation)
        T = mix.shape[-1]
        if T >= self.seg_frames:
            if self.deterministic:
                start = 0
            else:
                max_start = T - self.seg_frames
                start = 0 if max_start == 0 else random.randint(0, max_start)
            end = start + self.seg_frames
            mix = mix[..., start:end]
            stems = [s[..., start:end] for s in stems]
        else:
            # pad up to seg_frames
            pad = self.seg_frames - T
            mix = torch.nn.functional.pad(mix, (0, pad))
            stems = [torch.nn.functional.pad(s, (0, pad)) for s in stems]

        # Stack stems to shape (N, T). If mono, each is (1, T) → squeeze channel
        stems = torch.stack([s.squeeze(0) for s in stems], dim=0)  # (N, T)
        # Mix should be mono (1, T) → squeeze
        mix = mix.squeeze(0)                                       # (T,)

        return {
            "mix": mix,                # (T,)
            "stems": stems,            # (N, T)
            "num_sources": stems.shape[0],
            "sr": self.target_sr,
            "mix_path": str(mix_path),
        }
