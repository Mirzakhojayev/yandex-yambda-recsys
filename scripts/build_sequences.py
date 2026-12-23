"""For every table day, save each user's last 200 plays before that day's cut, plus the track catalog."""
from pathlib import Path

import polars as pl

from yambda_rec.catalog import build_catalog, load_mappings
from yambda_rec.data import GAP, VAL_END, VAL_START, load_events
from yambda_rec.sequences import recent_plays

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "data" / "processed" / "tables"
COLUMNS = ["uid", "item_id", "timestamp", "event_type", "played_ratio_pct", "is_organic"]


def main():
    events = load_events().filter(pl.col("timestamp") < VAL_END).select(COLUMNS).collect()
    # every track heard before the validation cut gets a vector; later tracks stay "unknown"
    known = events.lazy().filter(pl.col("timestamp") < VAL_START - GAP)
    catalog = build_catalog(known, *load_mappings())
    catalog.write_parquet(TABLES / "catalog.parquet")
    print(f"catalog: {catalog.height:,} tracks, {catalog['artist_idx'].max():,} artists", flush=True)

    for table_file in sorted(TABLES.glob("*.parquet")):
        if not (table_file.stem == "val" or table_file.stem.startswith("train_")):
            continue
        keys = pl.read_parquet(table_file, columns=["uid", "day_start"])
        start = keys["day_start"][0]
        users = keys.select("uid").unique()
        plays = recent_plays(events, users, catalog, cut=start - GAP)
        plays.write_parquet(TABLES / f"plays_{table_file.stem}.parquet")
        print(f"{table_file.stem}: {plays.height:,} users", flush=True)


if __name__ == "__main__":
    main()
