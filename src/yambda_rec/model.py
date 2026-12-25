"""Our model: a listening encoder pre-trained on next-play prediction, plus a scorer that
combines its taste vectors with the replay signals."""
import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch import nn

NOT_SIGNALS = ["uid", "item_id", "artist_id", "item_idx", "artist_idx", "day_start", "played", "liked"]
LABELS = ["played", "liked"]  # output 0 = Listen+, output 1 = Like
PLAY_FEATURES = 3  # time since the previous play, how much was played, chosen by the user or recommended


class Signals:
    """Turns the table's signal columns into numbers a network can read well."""

    def __init__(self, train: pl.DataFrame):
        self.names = [c for c in train.columns if c not in NOT_SIGNALS]
        x = self._squash(train)
        self.mean = np.nanmean(x, axis=0)
        self.std = np.nanstd(x, axis=0) + 1e-6

    def _squash(self, table: pl.DataFrame) -> np.ndarray:
        x = table.select(pl.col(self.names).cast(pl.Float32)).to_numpy()
        return np.sign(x) * np.log1p(np.abs(x))  # play counts range from 0 to thousands: shrink big ones

    def matrix(self, table: pl.DataFrame) -> np.ndarray:
        """Standardized signals, plus one 0/1 column per signal saying "this never happened"."""
        x = self._squash(table)
        missing = np.isnan(x)
        x = np.where(missing, 0.0, (x - self.mean) / self.std)
        return np.hstack([x, missing]).astype(np.float32)


def pad_plays(plays: pl.DataFrame, n: int) -> dict[str, np.ndarray]:
    """Plays as fixed-size arrays. Shorter histories are padded on the left (index 0), so the
    newest play always sits in the last column."""
    lengths = plays["item_idx"].list.len().fill_null(0).to_numpy().astype(np.int64)
    rows = np.repeat(np.arange(len(plays)), lengths)
    starts = np.repeat(np.cumsum(lengths) - lengths, lengths)
    cols = n - np.repeat(lengths, lengths) + (np.arange(lengths.sum()) - starts)  # left padding
    flat = plays.filter(pl.col("item_idx").list.len() > 0).select(
        pl.col("item_idx", "artist_idx", "gap_hours", "played", "organic").explode()
    )
    out = {
        "items": np.zeros((len(plays), n), np.int64),
        "artists": np.zeros((len(plays), n), np.int64),
        "features": np.zeros((len(plays), n, PLAY_FEATURES), np.float32),
        "mask": np.zeros((len(plays), n), bool),
    }
    out["items"][rows, cols] = flat["item_idx"].to_numpy()
    out["artists"][rows, cols] = flat["artist_idx"].to_numpy()
    out["features"][rows, cols] = np.stack([
        np.log1p(flat["gap_hours"].to_numpy()) / 10, flat["played"].to_numpy(), flat["organic"].to_numpy(),
    ], axis=1)
    out["mask"][rows, cols] = True
    return out


class ListeningEncoder(nn.Module):
    """Reads a user's plays in order. After every play it produces a taste vector meant to
    point at the track that comes next (only earlier plays are visible: a causal mask)."""

    def __init__(self, artist_of_item: np.ndarray, max_plays: int, own_vector: np.ndarray | None = None,
                 dim: int = 64, layers: int = 2, heads: int = 2):
        """own_vector[item_idx] says which tracks get a vector of their own. The others are too
        rare to learn one, so they are described by their artist alone."""
        super().__init__()
        n_artists = int(artist_of_item.max())
        own = np.ones(len(artist_of_item), bool) if own_vector is None else own_vector.copy()
        own[0] = False
        self.register_buffer("item_row", torch.from_numpy(np.where(own, np.cumsum(own), 0)), persistent=False)
        self.dim = dim
        self.register_buffer("artist_of_item", torch.from_numpy(artist_of_item.astype(np.int64)))
        self.item = nn.Embedding(int(own.sum()) + 1, dim, padding_idx=0)  # row 0 = padding, unknown or rare
        self.artist = nn.Embedding(n_artists + 1, dim, padding_idx=0)
        for table in (self.item, self.artist):  # start small, so early scores aren't huge
            nn.init.normal_(table.weight, std=0.02)
            table.weight.data[0] = 0
        self.play = nn.Linear(PLAY_FEATURES, dim)
        self.position = nn.Parameter(torch.zeros(max_plays, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, dim_feedforward=2 * dim, dropout=0.1,
                                           batch_first=True, norm_first=True)
        self.layers = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.finish = nn.Sequential(nn.Linear(3 * dim, dim), nn.ReLU(), nn.Linear(dim, 1))
        self.register_buffer("causal", torch.triu(torch.ones(max_plays, max_plays, dtype=torch.bool), 1))

    def track(self, items: torch.Tensor, artists: torch.Tensor | None = None) -> torch.Tensor:
        """A track's vector: its own part plus its artist's part (rare tracks lean on the artist)."""
        if artists is None:
            artists = self.artist_of_item[items]
        return self.item(self.item_row[items]) + self.artist(artists)

    def will_finish(self, taste: torch.Tensor, track: torch.Tensor) -> torch.Tensor:
        """How likely this user is to play at least half of this track, if it comes on (a logit)."""
        return self.finish(torch.cat([taste, track, taste * track], dim=-1)).squeeze(-1)

    def forward(self, items, artists, features) -> torch.Tensor:
        length = items.shape[1]
        h = self.track(items, artists) + self.play(features) + self.position[-length:]
        return self.norm(self.layers(h, mask=self.causal[:length, :length]))

    def user(self, items, artists, features) -> torch.Tensor:
        """Taste right after the newest play."""
        return self(items, artists, features)[:, -1]


def next_play_loss(encoder: ListeningEncoder, items, artists, features, mask, n_negatives: int = 1024):
    """Two lessons after each play. (1) If the next track was really listened to, score it above
    n_negatives random tracks. (2) For every next track, skipped or not: will the user finish it?"""
    guess = encoder(items, artists, features)[:, :-1]
    real = mask[:, 1:] & mask[:, :-1]
    guess, nxt = guess[real], items[:, 1:][real]
    listened = features[:, 1:, 1][real] >= 0.5
    track = encoder.track(nxt)
    finish_loss = F.binary_cross_entropy_with_logits(encoder.will_finish(guess, track), listened.float())

    guess, nxt, track = guess[listened], nxt[listened], track[listened]  # a skipped track is not a good answer
    positive = (guess * track).sum(-1, keepdim=True)
    random_items = torch.randint(1, len(encoder.artist_of_item), (n_negatives,), device=items.device)
    negative = guess @ encoder.track(random_items).T
    # a random pick can be the answer itself; -inf also works in half precision, -1e9 would not
    negative = negative.masked_fill(random_items[None, :] == nxt[:, None], float("-inf"))
    logits = torch.cat([positive, negative], dim=1)
    next_loss = F.cross_entropy(logits, torch.zeros(len(logits), dtype=torch.long, device=items.device))
    return next_loss, finish_loss


def mlp(n_in: int, hidden: int, zero_last: bool = False) -> nn.Sequential:
    net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                        nn.Linear(hidden, len(LABELS)))
    if zero_last:  # starts out adding nothing
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)
    return net


class OurModel(nn.Module):
    """score = replay part (the candidate's signals) + match part (your taste x the track).
    The pre-trained encoder is frozen, so this stage can't memorise the training days."""

    def __init__(self, n_signals: int, encoder: ListeningEncoder, hidden: int = 256):
        super().__init__()
        self.encoder = encoder.requires_grad_(False)
        d = encoder.dim
        self.replay = mlp(n_signals, hidden)
        self.match = mlp(n_signals + 3 * d + 1, hidden, zero_last=True)

    @torch.no_grad()
    def user(self, items, artists, features) -> torch.Tensor:
        self.encoder.eval()
        return self.encoder.user(items, artists, features)

    @torch.no_grad()
    def candidate(self, items, artists) -> torch.Tensor:
        return self.encoder.track(items, artists)

    def score(self, signals, user, track) -> torch.Tensor:
        """signals [..., S], track [..., D], user broadcast to every candidate of that user."""
        user = user.expand_as(track)
        dot = (user * track).sum(-1, keepdim=True)
        return self.replay(signals) + self.match(torch.cat([signals, user, track, user * track, dot], dim=-1))


def list_offsets(table: pl.DataFrame) -> np.ndarray:
    """Where each (day, user) list starts and ends. The table must be sorted by day_start, uid."""
    sizes = table.group_by("day_start", "uid", maintain_order=True).len()["len"].to_numpy()
    return np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)  # torch indexes with int64


def padded_index(offsets: np.ndarray, lists: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row numbers of several lists, padded to the longest one, and a mask of the real rows."""
    starts, ends = offsets[lists], offsets[lists + 1]
    index = starts[:, None] + np.arange((ends - starts).max())[None, :]
    mask = index < ends[:, None]
    return np.where(mask, index, 0), mask


def list_loss(scores: torch.Tensor, hits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """For each user's list: turn scores into shares that sum to 1, then punish the model
    for giving the real hits a small share. Lists without any hit teach nothing and are skipped."""
    log_share = torch.log_softmax(scores.masked_fill(~mask, -1e9), dim=1)
    hits = hits * mask
    n_hits = hits.sum(dim=1)
    keep = n_hits > 0
    if not keep.any():
        return scores.sum() * 0.0
    loss = -(hits * log_share).sum(dim=1)[keep] / n_hits[keep]
    # NDCG@10 gives a user with more hits (up to 10) more weight, so the training does too
    rank = torch.arange(10, device=scores.device)
    weight = ((rank < n_hits[keep, None]) / torch.log2(rank + 2.0)).sum(dim=1)
    return (loss * weight).sum() / weight.sum()
