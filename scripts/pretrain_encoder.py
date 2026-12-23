"""Pre-train the listening encoder: after every play, guess the next track.

Uses only plays before the earliest training day, so the encoder has never seen the days
whose answers the scorer is later trained on."""
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from yambda_rec.data import DAY, GAP, VAL_START, load_events
from yambda_rec.model import ListeningEncoder, next_play_loss, pad_plays
from yambda_rec.sequences import MAX_PLAYS, play_windows

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "data" / "processed" / "tables"
N_DAYS = 7  # must match the number of training days used by train_model.py
CUT = VAL_START - GAP - N_DAYS * DAY - GAP  # the cut of the earliest training day
EPOCHS = 3
WINDOWS_PER_BATCH = 128
LEARNING_RATE = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COLUMNS = ["uid", "item_id", "timestamp", "event_type", "played_ratio_pct", "is_organic"]


def artist_lookup(catalog: pl.DataFrame) -> np.ndarray:
    """artist_of_item[item_idx] = artist_idx (index 0 stays "unknown")."""
    out = np.zeros(catalog["item_idx"].max() + 1, np.int64)
    out[catalog["item_idx"].to_numpy()] = catalog["artist_idx"].to_numpy()
    return out


def main():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    catalog = pl.read_parquet(TABLES / "catalog.parquet")
    events = load_events().filter(pl.col("timestamp") < CUT).select(COLUMNS).collect()
    windows = pad_plays(play_windows(events, catalog, CUT), MAX_PLAYS)
    del events
    n = len(windows["items"])
    print(f"{n:,} windows, {windows['mask'].sum():,} plays, device {DEVICE}", flush=True)

    encoder = ListeningEncoder(artist_lookup(catalog), MAX_PLAYS).to(DEVICE)
    optimizer = torch.optim.Adam(encoder.parameters(), lr=LEARNING_RATE)
    for epoch in range(1, EPOCHS + 1):
        encoder.train()
        start, total, steps = time.time(), 0.0, 0
        order = rng.permutation(n)
        for b in range(0, n, WINDOWS_PER_BATCH):
            rows = order[b:b + WINDOWS_PER_BATCH]
            batch = {k: torch.from_numpy(v[rows]).to(DEVICE) for k, v in windows.items()}
            loss = next_play_loss(encoder, batch["items"], batch["artists"], batch["features"], batch["mask"])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total, steps = total + loss.item(), steps + 1
            if steps % 500 == 0:
                print(f"  epoch {epoch} step {steps}: loss {total / steps:.3f}", flush=True)
        print(f"epoch {epoch}: loss {total / steps:.3f}, {time.time() - start:.0f}s", flush=True)

    (ROOT / "models").mkdir(exist_ok=True)
    torch.save({"encoder": encoder.state_dict(), "artist_of_item": artist_lookup(catalog), "cut": CUT},
               ROOT / "models" / "encoder.pt")


if __name__ == "__main__":
    main()
