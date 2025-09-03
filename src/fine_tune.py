#!/usr/bin/env python3
# finetune_sep.py
# Supervised fine-tuning of pyannote/separation-ami-1.0 with stems (PIT SI-SNR)

import os, csv, random, argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np

import soundfile as sf
import torch
torch.cuda.empty_cache()
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor, EarlyStopping

# -------------------------
# Dataset for mix + stems
# -------------------------
class SeparationCSVDataset(Dataset):
    """
    Expects CSV with header: uri,mix,sources
      - 'mix' is a path relative to --root
      - 'sources' is a semicolon-separated list of stem paths (relative to --root)
    Returns dict:
      mix:   (T,) float32
      stems: (N, T) float32
    """

    def __init__(
        self,
        csv_path: str | Path,
        root: str | Path,
        target_sr: int = 16000,
        duration: float = 5.0,
        mono: bool = True,
        deterministic: bool = False,
        num_sources: int = 3,
    ):
        self.root = Path(root)
        self.sr = int(target_sr)
        self.seg_frames = int(round(duration * target_sr))
        self.mono = mono
        self.deterministic = deterministic
        self.num_sources = int(num_sources)
        self.items: List[Tuple[Path, List[Path]]] = []

        with open(csv_path) as f:
            reader = csv.DictReader(f)
            assert set(reader.fieldnames) >= {"uri", "mix", "sources"}, \
                f"CSV must have columns: uri,mix,sources (got {reader.fieldnames})"
            for row in reader:
                mix = self.root / row["mix"]
                stems = [self.root / p for p in row["sources"].split(";") if p]
                # keep rows that match requested N
                if len(stems) == self.num_sources:
                    self.items.append((mix, stems))

        if not self.items:
            raise SystemExit(
                f"[FATAL] No rows with exactly {self.num_sources} sources in {csv_path}."
            )

    def _read(self, path: Path) -> tuple[torch.Tensor, int]:
        # returns (C, T) float32, sr
        wav, sr = sf.read(str(path), dtype="float32", always_2d=True)  # (T, C)
        wav = torch.from_numpy(wav.T)                                  # (C, T)
        if self.mono and wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)                        # (1, T)
        return wav, sr

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        mix_path, stem_paths = self.items[idx]

        mix, sr_m = self._read(mix_path)
        stems, srs = [], [sr_m]
        for sp in stem_paths:
            s, sr = self._read(sp)
            stems.append(s)
            srs.append(sr)

        # strict SR check (resample offline if needed)
        if any(sr != self.sr for sr in srs):
            raise RuntimeError(f"Sample rate mismatch {srs}; expected {self.sr} Hz. Resample your data first.")

        # length align by min length (safe if your validator enforced equal frames)
        T = min([mix.shape[-1]] + [s.shape[-1] for s in stems])
        mix = mix[..., :T]
        stems = [s[..., :T] for s in stems]

        # crop/pad to segment length
        if T >= self.seg_frames:
            start = 0 if self.deterministic else random.randint(0, T - self.seg_frames)
            end = start + self.seg_frames
            mix = mix[..., start:end]
            stems = [s[..., start:end] for s in stems]
        else:
            pad = self.seg_frames - T
            mix = F.pad(mix, (0, pad))
            stems = [F.pad(s, (0, pad)) for s in stems]

        # squeeze channel, stack stems
        mix = mix.squeeze(0)                         # (T,)
        stems = torch.stack([s.squeeze(0) for s in stems], dim=0)  # (N, T)

        return {"mix": mix, "stems": stems}


# -------------------------
# SI-SNR + PIT utilities
# -------------------------
from itertools import permutations
import torch

def si_snr(ref: torch.Tensor, est: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    ref, est: (..., T)
    returns: (...,) SI-SNR in dB  (works with any leading dims)
    """
    ref = ref - ref.mean(dim=-1, keepdim=True)
    est = est - est.mean(dim=-1, keepdim=True)
    dot = torch.sum(est * ref, dim=-1, keepdim=True)
    ref_pow = torch.sum(ref ** 2, dim=-1, keepdim=True) + eps
    proj = (dot / ref_pow) * ref
    noise = est - proj
    ratio = (torch.sum(proj ** 2, dim=-1) + eps) / (torch.sum(noise ** 2, dim=-1) + eps)
    return 10 * torch.log10(ratio + eps)

def pit_neg_si_snr(targets: torch.Tensor, estimates: torch.Tensor) -> torch.Tensor:
    """
    Compute the negative Scale-Invariant Signal-to-Noise Ratio (SI-SNR) for all possible permutations of sources.

    Args:
        targets (torch.Tensor): Ground truth audio signals with shape (B, N, T),
            where B is the batch size, N is the number of sources, and T is the number of time frames.
        estimates (torch.Tensor): Estimated audio signals with shape (B, N, T).

    Returns:
        torch.Tensor: Negative SI-SNR loss for the best permutation with shape (B,).
    """
    B, N, T = targets.shape
    perms = torch.tensor(list(permutations(range(N))), device=targets.device)  # (P, N)
    P = perms.shape[0]

    # (B, P, N, T)
    est_exp  = estimates.unsqueeze(1).expand(B, P, N, T)
    idx      = perms.view(1, P, N, 1).expand(B, P, N, T)
    est_perm = torch.gather(est_exp, 2, index=idx)
    ref_perm = targets.unsqueeze(1).expand(B, P, N, T)

    # compute SI-SNR for all (B,P,N) then mean over N
    s = si_snr(ref_perm.reshape(B*P*N, T), est_perm.reshape(B*P*N, T)).view(B, P, N)
    s = s.mean(dim=2)               # (B, P)
    best = s.max(dim=1).values      # (B,)
    return -best.mean()



# -------------------------
# Lightning module wrapper
# -------------------------
class SepLightning(pl.LightningModule):
    """
    PyTorch Lightning module for training and evaluating a source separation model.

    This module wraps the training, validation, and testing steps, as well as the optimizer and scheduler setup.

    Args:
        model (torch.nn.Module): The source separation model to be trained.
        optimizer_config (dict): Configuration for the optimizer.
        scheduler_config (dict): Configuration for the learning rate scheduler.
    """
    def __init__(self, net: torch.nn.Module, num_sources: int, lr: float = 1e-4, weight_decay: float = 1e-4, grad_clip: float = 1.0):
        super().__init__()
        self.save_hyperparameters(ignore=["net"])
        self.net = net
        self.num_sources = num_sources
        self.lr = lr
        self.weight_decay = weight_decay
        self.grad_clip = grad_clip

    def forward(self, mix: torch.Tensor) -> torch.Tensor:
        """
        mix: (B, T)
        return: (B, N, T)
        """
        x = mix.unsqueeze(1)  # (B, 1, T)
        _ , out = self.net(x)
        out = out.permute(0, 2, 1) # (B, N, T)
        print(out.shape)
        # normalize to (B, N, T)
        # out = out.permute(0, 2, 1)  # (B, T, N)
        if out.ndim == 4 and out.shape[2] == 1:
            out = out.squeeze(2).permute(0, 2, 1)
              # (B, T, N)
        assert out.ndim == 3 and out.shape[1] == self.num_sources, \
            f"Expected output (B,{self.num_sources},T), got {tuple(out.shape)}"
        return out

    def training_step(self, batch, _):
        mix, tgt = batch["mix"], batch["stems"]
        est = self(mix)
        loss = pit_neg_si_snr(tgt, est)
        self.log("loss/train", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, _):
        mix, tgt = batch["mix"], batch["stems"]
        est = self(mix)
        loss = pit_neg_si_snr(tgt, est)
        self.log("loss/val", loss, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.lr, betas=(0.9, 0.98), weight_decay=self.weight_decay)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3, min_lr=1e-6)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "monitor": "loss/val"}}

    def on_after_backward(self):
        if self.hparams.grad_clip and self.hparams.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.parameters(), self.hparams.grad_clip)


# -------------------------
# Load trainable model
# -------------------------
def load_tatatonet_from_hf(hf_token: str) -> torch.nn.Module:
    """
    Loads the trainable AMI separation model (ToTaToNet) from HF.
    Returns the underlying torch.nn.Module that maps (B,1,T)->(B,N,T).
    """
    from pyannote.audio import Model
    m = Model.from_pretrained("pyannote/separation-ami-1.0", use_auth_token=hf_token)

    # Robustly get the underlying module across pyannote versions
    for attr in ("model", "backbone", "net", "separator", "separation"):
        if hasattr(m, attr) and isinstance(getattr(m, attr), torch.nn.Module):
            return getattr(m, attr)

    # Some versions make the LightningModule itself act as the nn.Module
    if isinstance(m, torch.nn.Module):
        return m

    # Fallback: show attributes to help debugging
    raise RuntimeError(f"Could not locate underlying nn.Module inside loaded Model. Found attrs: {dir(m)}")


# -------------------------
# Main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Dataset root (contains train/..., and CSVs are relative to this)")
    ap.add_argument("--train-csv", default="train.csv")
    ap.add_argument("--val-csv",   default="validation.csv")
    ap.add_argument("--hf-token",  required=True)
    ap.add_argument("--num-sources", type=int, default=3)
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--dur", type=float, default=5.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--precision", default="16-mixed", choices=["16-mixed", "32", "bf16-mixed"])
    ap.add_argument("--devices", type=int, default=1)
    ap.add_argument("--accel", default="gpu" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    pl.seed_everything(args.seed, workers=True)

    # Datasets & loaders
    train_ds = SeparationCSVDataset(
        csv_path=Path(args.root) / args.train_csv,
        root=args.root,
        target_sr=args.sr,
        duration=args.dur,
        mono=True,
        deterministic=False,
        num_sources=args.num_sources,
    )
    val_ds = SeparationCSVDataset(
        csv_path=Path(args.root) / args.val_csv,
        root=args.root,
        target_sr=args.sr,
        duration=args.dur,
        mono=True,
        deterministic=True,
        num_sources=args.num_sources,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True, drop_last=False)

    # Load trainable net initialized from HF weights
    net = load_tatatonet_from_hf(args.hf_token)

    # Lightning wrapper
    lit = SepLightning(net=net, num_sources=args.num_sources, lr=1e-4, weight_decay=1e-4, grad_clip=1.0)

    # Callbacks / Trainer
    ckpt = ModelCheckpoint(monitor="loss/val", mode="min", save_top_k=3, save_last=True, filename="sep-{epoch:02d}-{loss_val:.3f}")
    lrmon = LearningRateMonitor(logging_interval="epoch")
    es = EarlyStopping(monitor="loss/val", mode="min", patience=8, verbose=True)

    trainer = pl.Trainer(
        accelerator=args.accel,
        devices=args.devices,
        max_epochs=args.epochs,
        precision=args.precision,
        gradient_clip_val=1.0,
        callbacks=[ckpt, lrmon, es],
        log_every_n_steps=20,
    )

    trainer.fit(lit, train_loader, val_loader)
    print("[OK] Best checkpoint:", ckpt.best_model_path)

if __name__ == "__main__":
    main()


# python finetune_sep.py \
#   --root /path/to/data \
#   --train-csv train.csv \
#   --val-csv validation.csv \
#   --hf-token hf_xxx \
#   --num-sources 3 \
#   --epochs 20 --batch 8 --dur 5.0 --sr 16000