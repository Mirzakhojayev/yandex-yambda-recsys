"""Per-user listening sequences, built only from events before a cut."""
import polars as pl

MAX_PLAYS = 200
_PLAY_COLUMNS = ("item_idx", "artist_idx", "gap_hours", "played", "organic")


def build_sequences(train: pl.LazyFrame, catalog: pl.DataFrame) -> pl.DataFrame:
    """One row per user: uid and a list of item_idx in time order (oldest first)."""
    return (
        train.join(catalog.lazy().select("item_id", "item_idx"), on="item_id", how="inner")
        .sort(["uid", "timestamp", "item_id"])
        .group_by("uid", maintain_order=True)
        .agg(pl.col("item_idx"))
        .collect()
    )


def _with_play_features(listens: pl.DataFrame, catalog: pl.DataFrame) -> pl.DataFrame:
    """Listens sorted per user, with catalog indices and the per-play inputs of the encoder."""
    return (
        listens.join(catalog.select("item_id", "item_idx", "artist_idx"), on="item_id", how="left")
        .sort("uid", "timestamp", "item_id")
        .with_columns(
            pl.col("item_idx", "artist_idx").fill_null(0),
            (pl.col("timestamp").cast(pl.Int64).diff().over("uid").fill_null(0) / 3600)
            .cast(pl.Float32).alias("gap_hours"),
            (pl.col("played_ratio_pct").clip(0, 100) / 100).cast(pl.Float32).alias("played"),
            pl.col("is_organic").cast(pl.Float32).alias("organic"),
        )
    )


def recent_plays(
    events: pl.DataFrame, users: pl.DataFrame, catalog: pl.DataFrame, cut: int, n: int = MAX_PLAYS
) -> pl.DataFrame:
    """One row per user: their last n plays before the cut (oldest first) as parallel lists.
    Tracks missing from the catalog get index 0, which the model treats as "unknown"."""
    listens = events.filter((pl.col("timestamp") < cut) & (pl.col("event_type") == "listen"))
    return (
        _with_play_features(listens.join(users, on="uid", how="semi"), catalog)
        .group_by("uid", maintain_order=True).tail(n)
        .group_by("uid", maintain_order=True).agg(*_PLAY_COLUMNS)
    )


def play_windows(
    events: pl.DataFrame, catalog: pl.DataFrame, cut: int, n: int = MAX_PLAYS, min_plays: int = 20
) -> pl.DataFrame:
    """Every user's whole history before the cut, cut into windows of n plays counted back
    from the newest play. These are the encoder's pre-training examples."""
    listens = events.filter((pl.col("timestamp") < cut) & (pl.col("event_type") == "listen"))
    return (
        _with_play_features(listens, catalog)
        .with_columns(((pl.len().over("uid") - 1 - pl.int_range(pl.len()).over("uid")) // n).alias("window"))
        .group_by("uid", "window", maintain_order=True).agg(*_PLAY_COLUMNS)
        .filter(pl.col("item_idx").list.len() >= min_plays)
    )
