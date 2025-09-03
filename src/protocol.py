# protocol_local.py
from pyannote.database.protocol import Protocol
from pathlib import Path
import csv

class MySeparationProtocol(Protocol):
    def __init__(self, root, train_csv, dev_csv=None):
        super().__init__()
        self.root = Path(root)
        self._train_csv = self.root / train_csv
        self._dev_csv = self.root / dev_csv if dev_csv else None

    def _read_split(self, csv_path):
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                mix = self.root / row["mix"]
                sources = [self.root / p for p in row["sources"].split(";")]
                yield {"uri": row["uri"], "audio": mix, "sources": sources}

    def train(self):
        yield from self._read_split(self._train_csv)

    def development(self):
        if not self._dev_csv:
            return
        yield from self._read_split(self._dev_csv)

if __name__ == "__main__":
    # no registry, no YAML, no env var
    proto = MySeparationProtocol(
        root="/home/nikhil/source_separation/data",
        train_csv="train.csv",
        dev_csv="validation.csv",
    )
    print(next(proto.train()))
