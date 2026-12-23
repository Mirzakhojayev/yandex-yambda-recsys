"""Train our model on the training tables and score it on the validation day."""
import time
from pathlib import Path

from yambda_rec.gentle import Breaks  # first: limits CPU threads before polars and torch load

import numpy as np
import polars as pl
import torch

from yambda_rec.data import VAL_END, VAL_START, likes, listen_plus, load_events, split
from yambda_rec.discovery import load_encoder
from yambda_rec.evaluate import build_targets, num_items, report, top_100
from yambda_rec.model import (LABELS, OurModel, Signals, list_loss, list_offsets, pad_plays,
                              padded_index)
from yambda_rec.sequences import MAX_PLAYS

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "data" / "processed" / "tables"  # recent plays and the track catalog
FOUND = ROOT / "data" / "processed" / "tables_found_v2"  # candidates, including the encoder's discoveries
N_DAYS = 7
EPOCHS = 6
LISTS_PER_BATCH = 64
LEARNING_RATE = 2e-3
SEEDS = (0, 1, 2)  # train three times and average the scores: steadier than any single run
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load(names: list[str], catalog: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Tables sorted into (day, user) lists, with track/artist indices, and each list's plays."""
    table = pl.concat([pl.read_parquet(FOUND / f"{n}.parquet") for n in names]).sort("day_start", "uid")
    table = table.join(catalog.select("item_id", "item_idx", "artist_idx"), on="item_id", how="left") \
        .with_columns(pl.col("item_idx", "artist_idx").fill_null(0))
    plays = pl.concat([
        pl.read_parquet(TABLES / f"plays_{n}.parquet").with_columns(
            pl.lit(pl.read_parquet(FOUND / f"{n}.parquet", columns=["day_start"])["day_start"][0]).alias("day_start"))
        for n in names
    ])
    lists = table.select("day_start", "uid").unique(maintain_order=True)
    plays = lists.join(plays, on=["day_start", "uid"], how="left", maintain_order="left")
    return table, pad_plays(plays.with_columns(pl.col("item_idx").fill_null([])), MAX_PLAYS)


def to_device(arrays: dict) -> dict:
    return {k: torch.from_numpy(v).to(DEVICE) for k, v in arrays.items()}


def signals_to_device(signals: Signals, table: pl.DataFrame, piece: int = 500_000) -> torch.Tensor:
    """In pieces: building the whole matrix at once needs several extra GB of RAM."""
    x = torch.empty((len(table), 2 * len(signals.names)), device=DEVICE)
    for i in range(0, len(table), piece):
        x[i:i + piece] = torch.from_numpy(signals.matrix(table[i:i + piece])).to(DEVICE)
    return x


def user_vectors(model: OurModel, plays: dict) -> torch.Tensor:
    """Taste vector for every list. The encoder is frozen, so this is done once, not every step."""
    plays = to_device(plays)
    return torch.cat([
        model.user(plays["items"][i:i + 512], plays["artists"][i:i + 512], plays["features"][i:i + 512])
        for i in range(0, len(plays["items"]), 512)
    ])


def load_model(n_signals: int) -> OurModel:
    return OurModel(n_signals, load_encoder(ROOT / "models" / "encoder_v2.pt", DEVICE)).to(DEVICE)


def validation_targets() -> dict:
    out = {}
    for name, pick in (("Listen+", listen_plus), ("Like", likes)):
        past, day = split(pick(load_events()), VAL_START, VAL_END)
        out[name] = (build_targets(day), num_items(past))
    return out


@torch.no_grad()
def score_validation(models, signals, val, val_plays, targets) -> list[dict]:
    model = models[0]  # they all share the same frozen encoder
    users = user_vectors(model, val_plays)
    offsets = list_offsets(val)
    row_user = torch.from_numpy(np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))).to(DEVICE)
    items, artists = val["item_idx"].to_numpy().astype(np.int64), val["artist_idx"].to_numpy().astype(np.int64)
    scores = []
    for i in range(0, len(val), 500_000):  # in pieces: the whole day's signals don't fit in RAM at once
        part = slice(i, i + 500_000)
        x = torch.from_numpy(signals.matrix(val[part])).to(DEVICE)
        track = model.candidate(torch.from_numpy(items[part]).to(DEVICE), torch.from_numpy(artists[part]).to(DEVICE))
        user = users[row_user[part]]
        scores.append(torch.stack([m.score(x, user, track) for m in models]).mean(0).cpu().numpy())
    scores = np.concatenate(scores)
    rows = []
    for k, name in enumerate(targets):
        day_targets, n_items = targets[name]
        recs = top_100(val, scores[:, k], day_targets)
        rows.append(report(f"Our model / {name} / validation", recs, day_targets, n_items))
    return rows


def train_once(seed: int, x, y, items, artists, plays, offsets) -> OurModel:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_lists = len(offsets) - 1
    model = load_model(x.shape[1])
    users = user_vectors(model, plays)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LEARNING_RATE)
    steps = EPOCHS * -(-n_lists // LISTS_PER_BATCH)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)  # smaller steps towards the end
    start, breaks = time.time(), Breaks()
    for _ in range(EPOCHS):
        total, order = 0.0, rng.permutation(n_lists)
        for b in range(0, n_lists, LISTS_PER_BATCH):
            lists = order[b:b + LISTS_PER_BATCH]
            index, mask = padded_index(offsets, lists)
            index, mask = torch.from_numpy(index).to(DEVICE), torch.from_numpy(mask).to(DEVICE)
            user = users[torch.from_numpy(lists).to(DEVICE)][:, None, :]
            scores = model.score(x[index], user, model.candidate(items[index], artists[index]))
            hits = y[index]
            loss = sum(list_loss(scores[..., k], hits[..., k], mask) for k in range(len(LABELS)))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item()
            breaks.rest()
    print(f"run {seed}: last epoch loss {total / (steps / EPOCHS):.4f}, {time.time() - start:.0f}s", flush=True)
    return model


def main():
    catalog = pl.read_parquet(TABLES / "catalog.parquet")
    train, plays = load([f"train_{k:02d}" for k in range(1, N_DAYS + 1)], catalog)
    signals = Signals(train)
    x = signals_to_device(signals, train)
    y = torch.from_numpy(train.select(LABELS).to_numpy().astype(np.float32)).to(DEVICE)
    items = torch.from_numpy(train["item_idx"].to_numpy().astype(np.int64)).to(DEVICE)
    artists = torch.from_numpy(train["artist_idx"].to_numpy().astype(np.int64)).to(DEVICE)
    offsets = list_offsets(train)
    print(f"{train.height:,} rows, {len(offsets) - 1:,} lists, {len(signals.names)} signals, device {DEVICE}", flush=True)
    del train

    models = []
    for seed in SEEDS:
        model = train_once(seed, x, y, items, artists, plays, offsets)
        if models:
            model.encoder = models[0].encoder  # identical and frozen: keep one copy on the GPU
        models.append(model)
    del x, y, items, artists

    (ROOT / "models").mkdir(exist_ok=True)
    torch.save({"runs": [{"replay": m.replay.state_dict(), "match": m.match.state_dict()} for m in models],
                "signal_names": signals.names, "mean": signals.mean, "std": signals.std}, ROOT / "models" / "our_model.pt")

    val, val_plays = load(["val"], catalog)
    rows = score_validation(models, signals, val, val_plays, validation_targets())
    with pl.Config(tbl_cols=-1, fmt_str_lengths=60, float_precision=4, tbl_width_chars=200):
        print(pl.DataFrame(rows))


if __name__ == "__main__":
    main()
