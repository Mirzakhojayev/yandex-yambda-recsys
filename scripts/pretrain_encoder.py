"""Pre-train the listening encoder: after every play, guess the next track and whether it gets finished.

Uses only plays before the earliest training day, so the encoder has never seen the days
whose answers the scorer is later trained on. Saves after every epoch and resumes from the
last save if it is started again. `--try-steps N` times N steps and saves nothing."""
import argparse
import time
from pathlib import Path

from yambda_rec.gentle import Breaks  # first: limits CPU threads before polars and torch load

import numpy as np
import polars as pl
import torch

from yambda_rec.data import DAY, GAP, VAL_START, load_events
from yambda_rec.model import ListeningEncoder, next_play_loss, pad_plays
from yambda_rec.sequences import MAX_PLAYS, play_windows

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "data" / "processed" / "tables"
SAVE = ROOT / "models" / "encoder_v2.pt"
N_DAYS = 7  # must match the number of training days used by train_model.py
CUT = VAL_START - GAP - N_DAYS * DAY - GAP  # the cut of the earliest training day
SIZE = {"dim": 128, "layers": 2, "heads": 4}
MIN_PLAYS = 3  # rarer tracks (half the catalog, 1.2% of plays) are described by their artist alone
EPOCHS = 6
WINDOWS_PER_BATCH = 128
LEARNING_RATE = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COLUMNS = ["uid", "item_id", "timestamp", "event_type", "played_ratio_pct", "is_organic"]


def main(try_steps: int | None):
    torch.manual_seed(0)
    catalog = pl.read_parquet(TABLES / "catalog.parquet").sort("item_idx")
    artist_of_item = np.concatenate([[0], catalog["artist_idx"].to_numpy()]).astype(np.int64)
    events = load_events().filter(pl.col("timestamp") < CUT).select(COLUMNS).collect()
    windows = pad_plays(play_windows(events, catalog, CUT), MAX_PLAYS)
    del events
    own_vector = np.bincount(windows["items"][windows["mask"]], minlength=len(artist_of_item)) >= MIN_PLAYS
    n = len(windows["items"])
    steps_per_epoch = -(-n // WINDOWS_PER_BATCH)
    print(f"{n:,} windows, {steps_per_epoch:,} steps per epoch, {own_vector.sum():,} tracks with their own vector, "
          f"device {DEVICE}", flush=True)

    encoder = ListeningEncoder(artist_of_item, MAX_PLAYS, own_vector, **SIZE).to(DEVICE)
    optimizer = torch.optim.Adam(encoder.parameters(), lr=LEARNING_RATE)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS * steps_per_epoch, eta_min=1e-5)
    scaler = torch.amp.GradScaler(DEVICE)  # half precision: less GPU memory, faster
    first_epoch = 1
    if SAVE.exists() and not try_steps:
        saved = torch.load(SAVE, weights_only=False)
        encoder.load_state_dict(saved["encoder"])
        for part, name in ((optimizer, "optimizer"), (schedule, "schedule"), (scaler, "scaler")):
            part.load_state_dict(saved[name])
        first_epoch = saved["epoch"] + 1
        print(f"resuming after epoch {saved['epoch']}", flush=True)

    breaks = Breaks()
    for epoch in range(first_epoch, EPOCHS + 1):
        encoder.train()
        start, total = time.time(), np.zeros(2)
        order = np.random.default_rng(epoch).permutation(n)
        for step, b in enumerate(range(0, n, WINDOWS_PER_BATCH), start=1):
            rows = order[b:b + WINDOWS_PER_BATCH]
            batch = {k: torch.from_numpy(v[rows]).to(DEVICE) for k, v in windows.items()}
            with torch.autocast(DEVICE, dtype=torch.float16):
                losses = next_play_loss(encoder, batch["items"], batch["artists"], batch["features"], batch["mask"])
            optimizer.zero_grad()
            scaler.scale(sum(losses)).backward()
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            total += [part.item() for part in losses]
            breaks.rest()
            if step % 200 == 0 or step == try_steps:
                per_step = (time.time() - start) / step
                print(f"  epoch {epoch} step {step}: next {total[0] / step:.3f}, finish {total[1] / step:.3f}, "
                      f"{per_step:.2f}s/step, ~{(steps_per_epoch - step) * per_step / 60:.0f} min left in this epoch",
                      flush=True)
            if step == try_steps:
                if DEVICE == "cuda":
                    print(f"  peak GPU memory {torch.cuda.max_memory_reserved() / 1e9:.1f} GB")
                return
        print(f"epoch {epoch}: next {total[0] / step:.3f}, finish {total[1] / step:.3f}, "
              f"{(time.time() - start) / 60:.0f} min", flush=True)
        SAVE.parent.mkdir(exist_ok=True)
        torch.save({"encoder": encoder.state_dict(), "optimizer": optimizer.state_dict(),
                    "schedule": schedule.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                    "artist_of_item": artist_of_item, "own_vector": own_vector, "size": SIZE, "cut": CUT}, SAVE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--try-steps", type=int)
    main(parser.parse_args().try_steps)
