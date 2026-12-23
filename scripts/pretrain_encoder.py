"""Pre-train the listening encoder: after every play, guess the next track.

Uses only plays before the earliest training day, so the encoder has never seen the days
whose answers the scorer is later trained on. Saves after every epoch and resumes from the
last save if it is started again."""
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
SAVE = ROOT / "models" / "encoder.pt"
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
    catalog = pl.read_parquet(TABLES / "catalog.parquet")
    artist_of_item = artist_lookup(catalog)
    events = load_events().filter(pl.col("timestamp") < CUT).select(COLUMNS).collect()
    windows = pad_plays(play_windows(events, catalog, CUT), MAX_PLAYS)
    del events
    n = len(windows["items"])
    steps_per_epoch = -(-n // WINDOWS_PER_BATCH)
    print(f"{n:,} windows, {windows['mask'].sum():,} plays, {steps_per_epoch:,} steps per epoch, device {DEVICE}",
          flush=True)

    encoder = ListeningEncoder(artist_of_item, MAX_PLAYS).to(DEVICE)
    optimizer = torch.optim.Adam(encoder.parameters(), lr=LEARNING_RATE)
    scaler = torch.amp.GradScaler(DEVICE)  # half precision: less GPU memory, faster
    first_epoch = 1
    if SAVE.exists():
        saved = torch.load(SAVE, weights_only=False)
        encoder.load_state_dict(saved["encoder"])
        optimizer.load_state_dict(saved["optimizer"])
        first_epoch = saved["epoch"] + 1
        print(f"resuming after epoch {saved['epoch']}", flush=True)

    for epoch in range(first_epoch, EPOCHS + 1):
        encoder.train()
        start, total = time.time(), 0.0
        order = np.random.default_rng(epoch).permutation(n)
        for step, b in enumerate(range(0, n, WINDOWS_PER_BATCH), start=1):
            rows = order[b:b + WINDOWS_PER_BATCH]
            batch = {k: torch.from_numpy(v[rows]).to(DEVICE) for k, v in windows.items()}
            with torch.autocast(DEVICE, dtype=torch.float16):
                loss = next_play_loss(encoder, batch["items"], batch["artists"], batch["features"], batch["mask"])
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item()
            if step % 200 == 0:
                per_step = (time.time() - start) / step
                left = (steps_per_epoch - step) * per_step / 60
                print(f"  epoch {epoch} step {step}: loss {total / step:.3f}, {per_step:.2f}s/step, "
                      f"~{left:.0f} min left in this epoch", flush=True)
        print(f"epoch {epoch}: loss {total / step:.3f}, {(time.time() - start) / 60:.0f} min", flush=True)
        SAVE.parent.mkdir(exist_ok=True)
        torch.save({"encoder": encoder.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                    "artist_of_item": artist_of_item, "cut": CUT}, SAVE)


if __name__ == "__main__":
    main()
