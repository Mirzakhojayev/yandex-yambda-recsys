"""For every table day, save each user's last 200 plays before that day's cut, plus the track catalog."""
from yambda_rec.gentle import CPU_THREADS  # noqa: F401  first: limits CPU threads before polars loads

import polars as pl

from yambda_rec.catalog import build_catalog, load_mappings
from yambda_rec.data import DAY, GAP, load_events
from yambda_rec.sequences import recent_plays
from yambda_rec.signals import IS_FULL, IS_LIKE
from yambda_rec.stage import STAGE

COLUMNS = ["uid", "item_id", "timestamp", "event_type", "played_ratio_pct", "is_organic"]


def main():
    STAGE.tables.mkdir(parents=True, exist_ok=True)
    events = load_events().filter(pl.col("timestamp") < STAGE.start + DAY).select(COLUMNS).collect()
    # every track heard before the scored day's cut gets a vector; later tracks stay "unknown"
    known = events.lazy().filter(pl.col("timestamp") < STAGE.cut)
    catalog = build_catalog(known, *load_mappings())
    catalog.write_parquet(STAGE.tables / "catalog.parquet")
    print(f"catalog: {catalog.height:,} tracks, {catalog['artist_idx'].max():,} artists", flush=True)

    for name, start in STAGE.days.items():
        active = events.filter(pl.col("timestamp").is_between(start, start + DAY - 1) & (IS_FULL | IS_LIKE))
        plays = recent_plays(events, active.select("uid").unique(), catalog, cut=start - GAP)
        plays.write_parquet(STAGE.tables / f"plays_{name}.parquet")
        print(f"{name}: {plays.height:,} users", flush=True)


if __name__ == "__main__":
    main()
