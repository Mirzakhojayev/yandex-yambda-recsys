"""Rebuild the training tables with the encoder's discoveries added to the candidates.

Needs the encoder, which was trained only on plays before the earliest day built here.
Optional arguments: the names of the days to build (default: all), and --final."""
import sys
import time

from yambda_rec.gentle import CPU_THREADS  # noqa: F401  first: limits CPU threads before polars and torch load

import numpy as np
import polars as pl
import torch

from build_tables import COLUMNS, sample_negatives
from yambda_rec.catalog import load_mappings
from yambda_rec.data import DAY, GAP, load_events
from yambda_rec.discovery import find_tracks, load_encoder, taste_vectors, track_vectors
from yambda_rec.signals import build_table
from yambda_rec.stage import STAGE

OUT = STAGE.found
FOUND_PER_USER = 500
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def add_taste(table: pl.DataFrame, users: pl.DataFrame, catalog: pl.DataFrame, encoder, vectors, tracks) -> pl.DataFrame:
    """Two signals for every candidate, known or new: how well the track matches the user's taste,
    and how likely the user is to play at least half of it."""
    ids = table.select("uid", "item_id").join(users, on="uid", how="left", maintain_order="left") \
        .join(catalog.select("item_id", "item_idx"), on="item_id", how="left", maintain_order="left")
    row, item = (ids[c].fill_null(0).to_numpy().astype(np.int64) for c in ("row", "item_idx"))
    taste, finish = [], []
    for i in range(0, len(table), 250_000):
        user, track = vectors[row[i:i + 250_000]], tracks[item[i:i + 250_000]]
        taste.append((user * track).sum(1).cpu().numpy())
        finish.append(encoder.will_finish(user, track).sigmoid().cpu().numpy())
    unknown = ids["row"].is_null() | ids["item_idx"].is_null()
    return table.with_columns(
        pl.Series("taste", np.concatenate(taste), dtype=pl.Float32),
        pl.Series("finish_chance", np.concatenate(finish), dtype=pl.Float32),
    ).with_columns(pl.when(unknown).then(None).otherwise(pl.col("taste", "finish_chance")).name.keep())


def main(names: list[str]):
    OUT.mkdir(parents=True, exist_ok=True)
    catalog = pl.read_parquet(STAGE.tables / "catalog.parquet")
    artist_of = load_mappings()[0].group_by("item_id").agg(pl.col("artist_id").min()).collect()
    events = load_events().filter(pl.col("timestamp") < STAGE.start + DAY).select(COLUMNS).collect()
    first_play = events.filter(pl.col("event_type") == "listen").group_by("item_id").agg(pl.col("timestamp").min())
    first_play = catalog.join(first_play, on="item_id", how="left").sort("item_idx")["timestamp"] \
        .cast(pl.Int64).fill_null(STAGE.start + DAY).to_numpy()

    encoder = load_encoder(STAGE.encoder, DEVICE)
    tracks = track_vectors(encoder)
    id_of = np.concatenate([[0], catalog.sort("item_idx")["item_id"].to_numpy()])
    for name in names:
        t0 = time.time()
        start = STAGE.days[name]
        cut = start - GAP
        plays = pl.read_parquet(STAGE.tables / f"plays_{name}.parquet")
        users = plays.select("uid").with_row_index("row")
        vectors = taste_vectors(encoder, plays)

        heard = (
            events.lazy().filter((pl.col("timestamp") < cut) & (pl.col("event_type") == "listen"))
            .join(users.lazy(), on="uid").join(catalog.lazy().select("item_id", "item_idx"), on="item_id")
            .select("row", "item_idx").unique().collect()
        )
        exists = np.concatenate([[False], first_play < cut])
        best = find_tracks(vectors, tracks, heard, exists, FOUND_PER_USER)
        found = pl.DataFrame({
            "uid": np.repeat(users["uid"].to_numpy(), FOUND_PER_USER),
            "item_id": id_of[best.reshape(-1)].astype(np.uint32),
        })
        table = add_taste(build_table(events, artist_of, start, found), users, catalog, encoder, vectors, tracks)
        if name != STAGE.name:
            table = sample_negatives(table, seed=int(name[-2:]))
        table.write_parquet(OUT / f"{name}.parquet")
        print(f"{name}: {table.height:,} rows, {table['played'].sum():,} played, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if not a.startswith("--")] or list(STAGE.days))
