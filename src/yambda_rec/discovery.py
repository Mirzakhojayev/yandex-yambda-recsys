"""Discovery head: search the whole catalog for tracks a user has never heard but should like."""
import numpy as np
import polars as pl
import torch

from yambda_rec.model import ListeningEncoder, pad_plays
from yambda_rec.sequences import MAX_PLAYS


def load_encoder(path, device: str) -> ListeningEncoder:
    saved = torch.load(path, weights_only=False, map_location="cpu")
    encoder = ListeningEncoder(saved["artist_of_item"], MAX_PLAYS, saved["own_vector"], **saved["size"])
    encoder.load_state_dict(saved["encoder"])
    return encoder.to(device).eval()


@torch.no_grad()
def taste_vectors(encoder: ListeningEncoder, plays: pl.DataFrame) -> torch.Tensor:
    """One vector per row of `plays`: the user's taste right after their newest play."""
    arrays = pad_plays(plays, MAX_PLAYS)
    device = encoder.position.device
    parts = [torch.from_numpy(arrays[k]).to(device) for k in ("items", "artists", "features")]
    return torch.cat([encoder.user(*(p[i:i + 512] for p in parts)) for i in range(0, len(plays), 512)])


@torch.no_grad()
def track_vectors(encoder: ListeningEncoder) -> torch.Tensor:
    """One vector per catalog index."""
    return encoder.track(torch.arange(len(encoder.artist_of_item), device=encoder.position.device))


def find_tracks(
    users: torch.Tensor, tracks: torch.Tensor, heard: pl.DataFrame, exists: np.ndarray, k: int
) -> np.ndarray:
    """The k best-matching catalog indices per user, skipping tracks the user has heard and
    tracks nobody had played yet. `heard` has columns row (position in `users`) and item_idx."""
    heard = heard.sort("row")
    rows = heard["row"].to_numpy().astype(np.int64)
    items = torch.from_numpy(heard["item_idx"].to_numpy().astype(np.int64)).to(users.device)
    hidden = torch.from_numpy(~exists).to(users.device)
    best = []
    for a in range(0, len(users), 128):
        scores = (users[a:a + 128] @ tracks.T).masked_fill(hidden, -torch.inf)
        lo, hi = np.searchsorted(rows, [a, a + 128])
        scores[torch.from_numpy(rows[lo:hi] - a).to(users.device), items[lo:hi]] = -torch.inf
        best.append(scores.topk(k, dim=1).indices.cpu())
    return torch.cat(best).numpy()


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
