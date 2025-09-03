#!/usr/bin/env python3
# infer_sep.py
# Inference for a fine-tuned ToTaToNet separator (B,1,T -> B,N,T).
# - Loads a Lightning checkpoint saved by finetune_sep.py
# - Resamples to 16 kHz mono
# - Sliding-window inference (default: 5s window, 2.5s hop)
# - Overlap-add with sqrt-Hann to smooth boundaries
# - Writes N stems to WAV files

import argparse
from pathlib import Path
import math
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from fine_tune import SepLightning, load_tatatonet_from_hf  # adjust module name/path
import pydub

def read_mono_16k(path, target_sr=16000):
    # if file is mp3 convert to wav
    if str(path).lower().endswith(".mp3"):
        from pydub import AudioSegment
        wav_path = str(path) + ".wav"
        AudioSegment.from_mp3(path).export(wav_path, format="wav")
        path = wav_path
    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)  # (T, C)
    wav = torch.from_numpy(wav.T)                                   # (C, T)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)                         # (1, T)
    wav = wav.squeeze(0)                                            # (T,)
    if sr != target_sr:
        import torchaudio
        wav = torchaudio.functional.resample(wav, sr, target_sr)
        sr = target_sr
    return wav, sr

def sqrt_hann_window(win_length):
    # sqrt-Hann so that OLA of overlapping windows sums to ~1
    w = torch.hann_window(win_length, periodic=False)
    return torch.sqrt(w + 1e-8)

import torch

@torch.no_grad()
def load_net_from_ckpt(ckpt_path: str, hf_token: str | None = None):
    """
    Build the ToTaToNet architecture from HF, then load your fine-tuned weights.
    Returns (net, num_sources).
    """
    from pyannote.audio import Model
    base = Model.from_pretrained("pyannote/separation-ami-1.0", use_auth_token=hf_token)

    # find the underlying nn.Module
    net = None
    for attr in ("model", "backbone", "net", "separator", "separation"):
        if hasattr(base, attr) and isinstance(getattr(base, attr), torch.nn.Module):
            net = getattr(base, attr); break
    if net is None and isinstance(base, torch.nn.Module):
        net = base
    if net is None:
        raise RuntimeError("Could not locate nn.Module inside pyannote Model.")

    # load fine-tuned weights (only keys under 'net.')
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("state_dict", ckpt)
    net_state = {k[len("net."):]: v for k, v in state.items() if k.startswith("net.")}
    missing, unexpected = net.load_state_dict(net_state, strict=False)
    if missing or unexpected:
        print("[WARN] missing keys:", missing)
        print("[WARN] unexpected keys:", unexpected)

    # num_sources from hparams if present
    num_sources = None
    hp = ckpt.get("hyper_parameters", {})
    if isinstance(hp, dict):
        num_sources = hp.get("num_sources", None)

    net.eval()
    return net, num_sources

def forward_net(net: torch.nn.Module, mix_batch: torch.Tensor, num_sources: int | None = None) -> torch.Tensor:
    """
    mix_batch: (B, T) float32  -> returns (B, N, T)
    """
    x = mix_batch.unsqueeze(1)                   # (B,1,T)
    out = net(x)                                 # could be Tensor / tuple / dict
    if isinstance(out, (tuple, list)): out = out[0]
    if isinstance(out, dict):
        for k in ("separated","waveform","sources","outputs","y_hat"):
            if k in out: out = out[k]; break
    # normalize to (B,N,T)
    if out.ndim == 4 and out.shape[2] == 1:      # (B,N,1,T)
        out = out.squeeze(2)
    elif out.ndim == 4 and out.shape[1] == 1:    # (B,1,N,T)
        out = out.squeeze(1)
    elif out.ndim == 2:                          # (N,T) -> (B=1,N,T)
        out = out.unsqueeze(0)
    elif out.ndim == 3 and out.shape[2] > out.shape[1]:  # (B,T,N) -> (B,N,T)
        out = out.transpose(1, 2)
    if num_sources is not None and out.shape[1] != num_sources:
        print(f"[WARN] produced N={out.shape[1]} != expected {num_sources}")
    return out

@torch.no_grad()
def separate_long_form(model_ckpt, wav_path, outdir,
                       window_sec=5.0, hop_sec=2.5,
                       sr=16000, device=None, normalize=True):
    """
    model_ckpt: path to Lightning checkpoint saved by finetune_sep.py
    wav_path:   input mixture wav (any length)
    outdir:     directory to write stems (spk1.wav, spk2.wav, ...)
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # ---- load model ----
        # ---- load model (plain nn.Module) ----
    # net, num_sources = load_net_from_ckpt(model_ckpt, hf_token=None)  # or pass your HF token if needed
    # net.to(device).eval()
    # N = num_sources or 3

    net = load_tatatonet_from_hf(hf_token=None)  # or pass your HF token if needed
    lit = SepLightning.load_from_checkpoint(model_ckpt, net=net, num_sources=3, map_location="cpu")
    lit.eval().to(device)
    N = lit.num_sources


    # ---- read mixture ----
    mix, sr_read = read_mono_16k(wav_path, target_sr=sr)
    T = mix.numel()

    # ---- sliding window params ----
    win = int(round(window_sec * sr))
    hop = int(round(hop_sec * sr))
    if hop <= 0 or win <= 0:
        raise ValueError("window_sec and hop_sec must be positive.")

    # pad end so last chunk fits
    n_hops = 1 if T <= win else math.ceil((T - win) / hop) + 1
    total_len = (n_hops - 1) * hop + win
    pad = total_len - T
    if pad > 0:
        mix = F.pad(mix, (0, pad))

    # prepare OLA buffers
    acc = torch.zeros(N, mix.shape[0], device=device)   # (N, total_len)
    wsum = torch.zeros_like(mix, device=device)         # (total_len,)
    win_fn = sqrt_hann_window(win).to(device)

    # process in chunks
    for i in range(n_hops):
        s = i * hop
        e = s + win
        chunk = mix[s:e].to(device)                # (win,)
        out = lit(chunk.unsqueeze(0))              # (1, N, win)
        out = out.squeeze(0) * win_fn              # (N, win)
        acc[:, s:e] += out
        wsum[s:e] += win_fn



    # avoid div by zero, normalize OLA
    wsum = wsum.clamp_min(1e-8)
    stems = (acc / wsum.unsqueeze(0)).cpu()             # (N, total_len)

    # trim pad back to original length
    stems = stems[:, :T]

    # optional peak-normalize per stem (safer for writing)
    if normalize:
        peak = stems.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
        stems = (stems / peak).clamp(-1.0, 1.0)

    # ---- write files ----
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    base = Path(wav_path).stem
    paths = []
    for k in range(N):
        p = outdir / f"{base}_spk{k+1}.wav"
        sf.write(str(p), stems[k].numpy(), sr)
        paths.append(p)
    return paths

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to best checkpoint (from finetune_sep.py)")
    ap.add_argument("--wav",  required=True, help="Path to mixture WAV to separate")
    ap.add_argument("--outdir", required=True, help="Output directory for stems")
    ap.add_argument("--dur", type=float, default=5.0, help="Window duration (s)")
    ap.add_argument("--hop", type=float, default=2.5, help="Hop (s)")
    ap.add_argument("--sr",  type=int, default=16000, help="Target sample rate")
    ap.add_argument("--cpu", action="store_true", help="Force CPU")
    args = ap.parse_args()

    device = "cpu" if args.cpu else None
    paths = separate_long_form(args.ckpt, args.wav, args.outdir,
                               window_sec=args.dur, hop_sec=args.hop,
                               sr=args.sr, device=device)
    print("[OK] wrote:")
    for p in paths:
        print(" -", p)

if __name__ == "__main__":
    main()
# python infer_sep.py \
#   --ckpt /path/to/sep-epoch.ckpt \
#   --wav /path/to/mix.wav \
#   --outdir /path/to/outs \
#   --dur 5.0 --hop 2.5