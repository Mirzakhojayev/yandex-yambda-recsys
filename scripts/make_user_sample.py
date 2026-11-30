"""Save every event of 100 random heavy users (above-average listen count) for hands-on analysis.

Only the training period is kept (everything before the test gap), so nothing we learn
from looking at the sample can leak test-day information into model design.
"""
from pathlib import Path

import polars as pl

from yambda_rec.catalog import load_mappings
from yambda_rec.data import GAP, TEST_START, load_events

N_USERS = 100
SEED = 42
OUT = Path(__file__).resolve().parents[1] / "data" / "processed" / "sample_100_heavy_users.parquet"


def main():
    events = load_events().filter(pl.col("timestamp") < TEST_START - GAP)

    listens_per_user = (
        events.filter(pl.col("event_type") == "listen")
        .group_by("uid")
        .agg(pl.len().alias("listens"))
        .collect()
    )
    mean_listens = listens_per_user["listens"].mean()
    heavy = listens_per_user.filter(pl.col("listens") > mean_listens)
    chosen = heavy.sample(N_USERS, seed=SEED).select("uid")

    artist_map, album_map = load_mappings()
    sample = (
        events.join(chosen.lazy(), on="uid", how="semi")
        .join(artist_map.group_by("item_id").agg(pl.col("artist_id").min()), on="item_id", how="left")
        .join(album_map.group_by("item_id").agg(pl.col("album_id").min()), on="item_id", how="left")
        .sort(["uid", "timestamp", "item_id"])
        .collect()
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    sample.write_parquet(OUT)
    print(f"mean listens per user: {mean_listens:.0f}; heavy users: {heavy.height} of {listens_per_user.height}")
    print(f"saved {sample.height:,} rows for {N_USERS} users to {OUT}")
    print(sample.group_by("event_type").agg(pl.len()).sort("len", descending=True))


if __name__ == "__main__":
    main()
