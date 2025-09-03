import os
import soundfile as sf
from pathlib import Path
import numpy as np

DATA_ROOT = Path("/home/nikhil/source_separation/data")
TRAIN_CSV = DATA_ROOT / "train.csv"
TARGET_SR = 16000

def validate():
    errors = []
    with open(TRAIN_CSV, "r") as f:
        next(f)  # Skip header
        for line in f:
            uri, mix, sources = line.strip().split(",")
            mix_path = DATA_ROOT / mix
            source_paths = [DATA_ROOT / s for s in sources.split(";")]

            # Check mix
            mix_data, mix_sr = sf.read(mix_path)
            if mix_sr != TARGET_SR:
                errors.append(f"{mix_path} has sample rate {mix_sr}, expected {TARGET_SR}.")
            if mix_data.ndim != 1:
                errors.append(f"{mix_path} is not mono.")

            # Check sources
            for source_path in source_paths:
                source_data, source_sr = sf.read(source_path)
                if source_sr != TARGET_SR:
                    errors.append(f"{source_path} has sample rate {source_sr}, expected {TARGET_SR}.")
                if source_data.ndim != 1:
                    errors.append(f"{source_path} is not mono.")
                if len(source_data) != len(mix_data):
                    errors.append(f"{source_path} length {len(source_data)} does not match mix length {len(mix_data)}.")

    if errors:
        print("Validation failed with the following errors:")
        for error in errors:
            print(f"- {error}")
        exit(1)
    else:
        print("All files validated successfully.")

if __name__ == "__main__":
    validate()
