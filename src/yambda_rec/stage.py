"""Which day the scripts work towards: the validation day, or the test day when run with --final.

Every script that depends on dates or output folders takes them from STAGE, so the final run
is the same code as the validation run, moved forward to the test day."""
import sys
from dataclasses import dataclass
from pathlib import Path

from yambda_rec.data import DAY, GAP, TEST_START, VAL_END, VAL_START

ROOT = Path(__file__).resolve().parents[2]
N_TRAIN_DAYS = 7


@dataclass(frozen=True)
class Stage:
    name: str          # also the name of the scored day's table
    start: int         # first second of the scored day
    end: int | None    # None = until the end of the data, as in the official test split
    tables: Path       # recent plays and the track catalog
    found: Path        # candidates with their signals, and the models' scores
    models: Path
    encoder: Path
    results: Path

    @property
    def cut(self) -> int:
        """Nothing at or after this moment may be known when the scored day is predicted."""
        return self.start - GAP

    @property
    def train_days(self) -> dict[str, int]:
        """Training day -> its first second. Day 1 ends exactly at the cut."""
        return {f"train_{k:02d}": self.cut - k * DAY for k in range(1, N_TRAIN_DAYS + 1)}

    @property
    def days(self) -> dict[str, int]:
        return {self.name: self.start} | self.train_days

    @property
    def encoder_cut(self) -> int:
        """The encoder is pre-trained only on plays before the earliest training day's cut."""
        return min(self.train_days.values()) - GAP


PROCESSED, MODELS, RESULTS = ROOT / "data" / "processed", ROOT / "models", ROOT / "results"
VALIDATION = Stage("val", VAL_START, VAL_END, PROCESSED / "tables", PROCESSED / "tables_found_v2",
                   MODELS, MODELS / "encoder_v2.pt", RESULTS / "validation.csv")
FINAL = Stage("test", TEST_START, None, PROCESSED / "tables_final", PROCESSED / "tables_found_final",
              MODELS / "final", MODELS / "final" / "encoder.pt", RESULTS / "test.csv")
STAGE = FINAL if "--final" in sys.argv else VALIDATION
