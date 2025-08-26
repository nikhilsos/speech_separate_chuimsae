from pyannote.database.protocol import Protocol
from pathlib import Path
import csv

class MySeparationProtocol(Protocol):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # safer: fetch root from the config
        self.root = Path(self.preprocessors.get("root", "/home/nikhil/source_separation/data"))

    def _read_split(self, split_csv):
        with open(self.root / split_csv) as f:
            reader = csv.DictReader(f)
            for row in reader:
                mix = self.root / row["mix"]
                sources = [self.root / p for p in row["sources"].split(";")]
                yield {"uri": row["uri"], "audio": mix, "sources": sources}

    def train(self):
        for item in self._read_split(self.train["files"][0]):
            yield item

    def development(self):
        for item in self._read_split(self.development["files"][0]):
            yield item

if __name__ == "__main__":
    from pyannote.database import get_protocol
    import os

    os.environ["PYANNOTE_DATABASE_CONFIG"] = "/home/nikhil/source_separation/data/database.yml"
    protocol = get_protocol("MyMixDB.Separation.myset")

    print(protocol)

    for item in protocol.train():
        print(item)
        break
