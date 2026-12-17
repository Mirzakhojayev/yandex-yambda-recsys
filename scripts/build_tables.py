"""Build the training tables: many past days (easy negatives sampled) and the full validation day."""
from pathlib import Path

import polars as pl

from yambda_rec.catalog import load_mappings
from yambda_rec.data import DAY, GAP, VAL_END, VAL_START, load_events
from yambda_rec.signals import build_table

OUT = Path(__file__).resolve().parents[1] / "data" / "processed" / "tables"
N_DAYS = 14
KEEP_NEGATIVES = 0.1
COLUMNS = ["uid", "item_id", "timestamp", "event_type", "played_ratio_pct", "is_organic"]


def sample_negatives(table: pl.DataFrame, seed: int) -> pl.DataFrame:
    """Keep every played or liked track, and a random 10% of the rest."""
    positive = (pl.col("played") == 1) | (pl.col("liked") == 1)
    negatives = table.filter(~positive).sample(fraction=KEEP_NEGATIVES, seed=seed)
    return pl.concat([table.filter(positive), negatives]).sort("uid", "item_id")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    artist_of = load_mappings()[0].group_by("item_id").agg(pl.col("artist_id").min()).collect()
    events = load_events().filter(pl.col("timestamp") < VAL_END).select(COLUMNS).collect()

    build_table(events, artist_of, VAL_START).write_parquet(OUT / "val.parquet")
    print("validation day done", flush=True)
    for k in range(1, N_DAYS + 1):
        start = VAL_START - GAP - k * DAY  # day 1 ends exactly where validation's past ends
        table = sample_negatives(build_table(events, artist_of, start), seed=k)
        table.write_parquet(OUT / f"train_{k:02d}.parquet")
        print(f"training day {k}: {table.height:,} rows, {table['played'].mean():.1%} played", flush=True)


if __name__ == "__main__":
    main()