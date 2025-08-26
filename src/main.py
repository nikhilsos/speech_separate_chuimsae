# instantiate the pipeline
import warnings
warnings.filterwarnings("ignore")
from pyannote.audio import Pipeline
pipeline = Pipeline.from_pretrained(
  "pyannote/speech-separation-ami-1.0",
  use_auth_token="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")



# run the pipeline on an audio file
diarization, sources = pipeline("52.wav")

# dump the diarization output to disk using RTTM format
with open("audio.rttm", "w") as rttm:
    diarization.write_rttm(rttm)

import numpy as np
import scipy.io.wavfile
import numpy as np
from scipy.io import wavfile
diarization, sources = pipeline("52.wav")

import numpy as np
from fractions import Fraction
from scipy.signal import resample_poly
from scipy.io import wavfile

# Run your pipeline
diarization, sources = pipeline("52.wav")

# Save RTTM
with open("audio.rttm", "w") as rttm:
    diarization.write_rttm(rttm)

# pyannote separation is 16 kHz
orig_sr = getattr(sources, "sample_rate", 16000)

# Get numpy array [T, N]
src = sources.data
try:
    import torch
    if hasattr(torch, "Tensor") and isinstance(src, torch.Tensor):
        src = src.detach().cpu().numpy()
except Exception:
    pass
src = np.asarray(src)
if src.ndim == 1:
    src = src[:, None]

labels = list(diarization.labels())
num_tracks = min(src.shape[1], len(labels))

def resample_to(audio, orig_sr, target_sr):
    # High-quality bandlimited resampling
    frac = Fraction(target_sr, orig_sr).limit_denominator()
    up, down = frac.numerator, frac.denominator
    return resample_poly(audio, up, down)

TARGET_SR = 44100  # use 44100 or 48000 if you really need it

for i in range(num_tracks):
    spk = labels[i]
    a16 = (src[:, i]).astype(np.float32)

    # 1) Always save a native 16 kHz master (cleanest, no time warp)
    wavfile.write(f"{spk}_16k.wav", orig_sr, a16)

    # 2) If you also want 48 kHz, actually RESAMPLE:
    a48 = resample_to(a16, orig_sr, TARGET_SR).astype(np.float32)
    wavfile.write(f"{spk}_{TARGET_SR//1000}k.wav", TARGET_SR, a48)
