"""The published model: write it as safetensors, load it from a folder or Hugging Face, and recommend.

config.json              sizes, signal names and blend settings
encoder.safetensors      the listening encoder, and which Yambda track each of its vectors belongs to
scorer.safetensors       our scoring model, trained three times
lgbm_*.txt               the LightGBM models of the blend"""
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file

from yambda_rec.discovery import add_taste, find_tracks, taste_vectors, track_vectors
from yambda_rec.model import LABELS, ListeningEncoder, OurModel, Signals
from yambda_rec.sequences import MAX_PLAYS, recent_plays
from yambda_rec.signals import candidates_with_signals

FOUND_PER_USER = 500
FILES = ["config.json", "encoder.safetensors", "scorer.safetensors", "lgbm_played.txt", "lgbm_liked.txt"]
PIECE = 500_000


@dataclass
class Release:
    config: dict
    encoder: ListeningEncoder
    models: list[OurModel]
    signals: Signals
    lgbm: dict[str, lgb.Booster]
    catalog: pl.DataFrame  # item_id, item_idx, artist_idx


def save_release(folder: Path, encoder_file: Path, scorer_file: Path, lgbm_folder: Path, item_id: np.ndarray,
                 config: dict) -> None:
    """item_id[item_idx] is the Yambda id of every track the encoder knows; index 0 means "unknown"."""
    folder.mkdir(parents=True, exist_ok=True)
    encoder = torch.load(encoder_file, weights_only=False, map_location="cpu", mmap=True)
    scorer = torch.load(scorer_file, weights_only=False, map_location="cpu")
    extra = {"own_vector": torch.from_numpy(encoder["own_vector"]), "item_id": torch.from_numpy(item_id)}
    save_file({f"encoder.{k}": v.contiguous() for k, v in encoder["encoder"].items()} | extra,
              folder / "encoder.safetensors")
    weights = {f"runs.{i}.{part}.{k}": v.cpu().contiguous() for i, run in enumerate(scorer["runs"])
               for part, state in run.items() for k, v in state.items()}
    save_file(weights | {k: torch.from_numpy(scorer[k]) for k in ("mean", "std")}, folder / "scorer.safetensors")
    for label in LABELS:
        shutil.copyfile(lgbm_folder / f"lgbm_{label}.txt", folder / f"lgbm_{label}.txt")
    config = {"encoder": encoder["size"] | {"max_plays": MAX_PLAYS}, "runs": len(scorer["runs"]),
              "signals": scorer["signal_names"], "found_per_user": FOUND_PER_USER} | config
    (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def load_release(source: str | Path, device: str = "cpu") -> Release:
    """`source` is a folder, or the name of a Hugging Face repository."""
    folder = Path(source)
    if not folder.is_dir():
        folder = Path(snapshot_download(str(source), allow_patterns=FILES))
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))

    tensors = load_file(folder / "encoder.safetensors")
    item_id, own_vector = tensors.pop("item_id").numpy(), tensors.pop("own_vector").numpy()
    state = {k.removeprefix("encoder."): v for k, v in tensors.items()}
    encoder = ListeningEncoder(state["artist_of_item"].numpy(), own_vector=own_vector, **config["encoder"])
    encoder.load_state_dict(state)
    encoder = encoder.to(device).eval()
    catalog = pl.DataFrame({
        "item_id": item_id[1:], "item_idx": np.arange(1, len(item_id), dtype=np.uint32),
        "artist_idx": state["artist_of_item"].numpy()[1:].astype(np.uint32),
    })

    tensors = load_file(folder / "scorer.safetensors")
    signals = Signals.__new__(Signals)  # filled with the saved statistics instead of a training table
    signals.names, signals.mean, signals.std = config["signals"], tensors.pop("mean").numpy(), tensors.pop("std").numpy()
    models = []
    for i in range(config["runs"]):
        model = OurModel(2 * len(signals.names), encoder)
        for part in ("replay", "match"):
            prefix = f"runs.{i}.{part}."
            getattr(model, part).load_state_dict(
                {k.removeprefix(prefix): v for k, v in tensors.items() if k.startswith(prefix)})
        models.append(model.to(device).eval())
    lgbm = {label: lgb.Booster(model_file=str(folder / f"lgbm_{label}.txt")) for label in LABELS}
    return Release(config, encoder, models, signals, lgbm, catalog)


@torch.no_grad()
def score(release: Release, table: pl.DataFrame, users: pl.DataFrame, vectors: torch.Tensor) -> pl.DataFrame:
    """uid, item_id, known, and three scores per target: ours, LightGBM's and the blend.
    `vectors` holds one taste vector per row of `users` (columns row, uid)."""
    device = vectors.device
    ids = table.select("uid", "item_id").join(users, on="uid", how="left", maintain_order="left") \
        .join(release.catalog, on="item_id", how="left", maintain_order="left")
    row, item, artist = (torch.from_numpy(ids[c].fill_null(0).to_numpy().astype(np.int64)).to(device)
                         for c in ("row", "item_idx", "artist_idx"))
    ours, lgbm = [], {label: [] for label in LABELS}
    for i in range(0, len(table), PIECE):
        part, rows = table[i:i + PIECE], slice(i, i + PIECE)
        x = torch.from_numpy(release.signals.matrix(part)).to(device)
        track = release.encoder.track(item[rows], artist[rows])
        ours.append(torch.stack([m.score(x, vectors[row[rows]], track) for m in release.models]).mean(0).cpu().numpy())
        x = part.select(pl.col(release.signals.names).cast(pl.Float32)).to_numpy()
        for label in LABELS:
            lgbm[label].append(release.lgbm[label].predict(x, raw_score=True))
    ours, out = np.concatenate(ours).astype(np.float64), table.select("uid", "item_id", "known")
    blend = release.config["blend"]
    for k, label in enumerate(LABELS):
        a, b, spread = ours[:, k], np.concatenate(lgbm[label]), blend["spread"][label]
        mixed = (1 - blend["lgbm_share"]) * a / spread["ours"] + blend["lgbm_share"] * b / spread["lgbm"]
        out = out.with_columns(pl.Series(f"{label}_ours", a), pl.Series(f"{label}_lgbm", b), pl.Series(label, mixed))
    return out


def score_users(release: Release, events: pl.DataFrame, artist_of: pl.DataFrame, uids: list[int], cut: int
                ) -> pl.DataFrame:
    """Find and score every candidate track for these users, using only events before `cut`.
    `events` must hold everyone's events: popularity is one of the signals."""
    past = events.filter(pl.col("timestamp") < cut)
    wanted = pl.DataFrame({"uid": uids}, schema={"uid": past["uid"].dtype}).unique().sort("uid")
    users = wanted.join(past, on="uid", how="semi", maintain_order="left").with_row_index("row")
    if users.is_empty():
        raise ValueError("none of these users did anything before the cut")
    plays = users.join(recent_plays(past, users, release.catalog, cut), on="uid", how="left", maintain_order="left")
    listeners = users.filter(plays["item_idx"].is_not_null())  # a few users only ever liked tracks
    plays = plays.with_columns(pl.col("item_idx").fill_null([]))
    vectors, tracks = taste_vectors(release.encoder, plays), track_vectors(release.encoder)

    listens = past.lazy().filter(pl.col("event_type") == "listen")
    index = release.catalog.lazy().select("item_id", "item_idx")
    heard = listens.join(users.lazy(), on="uid").join(index, on="item_id").select("row", "item_idx").unique().collect()
    exists = np.zeros(len(tracks), bool)
    exists[listens.select("item_id").unique().join(index, on="item_id").collect()["item_idx"].to_numpy()] = True
    n = release.config["found_per_user"]
    best = find_tracks(vectors, tracks, heard, exists, n)[listeners["row"].to_numpy()]
    found = pl.DataFrame({
        "uid": np.repeat(listeners["uid"].to_numpy(), n),
        "item_id": release.catalog["item_id"].to_numpy()[best.reshape(-1) - 1],
    })
    table = candidates_with_signals(past, users.select("uid"), artist_of, cut, found)
    table = add_taste(table, listeners, release.catalog, release.encoder, vectors, tracks)
    return score(release, table, users, vectors)


def top(scores: pl.DataFrame, target: str = "played", k: int = 10, new_only: bool = False) -> pl.DataFrame:
    """Each user's k best tracks for one target ("played" = Listen+, "liked" = Like)."""
    if new_only:
        scores = scores.filter(~pl.col("known"))
    return (
        scores.sort(["uid", target, "item_id"], descending=[False, True, False])
        .group_by("uid", maintain_order=True).head(k)
        .select("uid", "item_id", "known", pl.col(target).alias("score"))
    )
