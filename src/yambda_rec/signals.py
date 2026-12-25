"""Training table for one target day: candidates + signals + what really happened."""
import polars as pl

from yambda_rec.candidates import HOUR, build_candidates, decayed
from yambda_rec.data import DAY, GAP, LISTEN_THRESHOLD

IS_LISTEN = pl.col("event_type") == "listen"
IS_FULL = IS_LISTEN & (pl.col("played_ratio_pct") >= LISTEN_THRESHOLD)
IS_LIKE = pl.col("event_type") == "like"


def track_signals(own: pl.DataFrame, cut: int) -> pl.DataFrame:
    """What this user did with this track before the cut."""
    age = cut - pl.col("timestamp").cast(pl.Int64)
    full = pl.col("played_ratio_pct") >= LISTEN_THRESHOLD
    return own.filter(IS_LISTEN).sort("timestamp").group_by("uid", "item_id").agg(
        pl.len().alias("plays"),
        full.sum().alias("full_plays"),
        (age <= DAY).sum().alias("plays_1d"),
        (age <= 7 * DAY).sum().alias("plays_7d"),
        (age <= 30 * DAY).sum().alias("plays_30d"),
        (age.min() / HOUR).alias("hours_since_last"),
        (age.max() / DAY).alias("days_since_first"),
        (1 - full.tail(5).mean()).alias("skip_rate_last5"),
        pl.col("is_organic").mean().alias("organic_share"),
        decayed(cut, 72).alias("decayed_plays"),
    )


def like_signals(own: pl.DataFrame) -> pl.DataFrame:
    """1 = liked right now, -1 = the user took the like back."""
    last = pl.col("event_type").last()
    return (
        own.filter(pl.col("event_type").is_in(["like", "unlike"]))
        .sort("timestamp").group_by("uid", "item_id")
        .agg(pl.when(last == "like").then(1).otherwise(-1).alias("liked_now"))
    )


def artist_signals(own: pl.DataFrame, cut: int) -> pl.DataFrame:
    """How much this user plays this artist."""
    return own.filter(IS_LISTEN).group_by("uid", "artist_id").agg(
        pl.len().alias("artist_plays"),
        (pl.col("timestamp") >= cut - 30 * DAY).sum().alias("artist_plays_30d"),
    )


def global_signals(past: pl.DataFrame, cut: int) -> pl.DataFrame:
    """How everyone treats this track."""
    last_day = pl.col("timestamp") >= cut - DAY
    last_week = pl.col("timestamp") >= cut - 7 * DAY
    return past.group_by("item_id").agg(
        (IS_FULL & last_day).sum().alias("global_plays_1d"),
        (IS_FULL & last_week).sum().alias("global_plays_7d"),
        (IS_LIKE & last_week).sum().alias("global_likes_7d"),
        (IS_FULL.sum() / IS_LISTEN.sum()).alias("global_full_rate"),
        (IS_LISTEN.sum() / pl.col("uid").n_unique()).alias("global_plays_per_user"),
    )


def user_signals(own: pl.DataFrame, cut: int) -> pl.DataFrame:
    """What kind of listener this is, over the last 30 days."""
    recent = own.filter(IS_LISTEN & (pl.col("timestamp") >= cut - 30 * DAY))
    return recent.group_by("uid").agg(
        pl.len().alias("user_plays_30d"),
        (1 - pl.col("item_id").n_unique() / pl.len()).alias("user_repeat_share"),
        pl.col("is_organic").mean().alias("user_organic_share"),
    )


def candidates_with_signals(
    past: pl.DataFrame, users: pl.DataFrame, artist_of: pl.DataFrame, cut: int, found: pl.DataFrame | None = None
) -> pl.DataFrame:
    """Every candidate track of these users with its signals. `past` holds only events before `cut`."""
    own = past.join(users, on="uid", how="semi").join(artist_of, on="item_id", how="left")
    return (
        build_candidates(past, users, artist_of, cut, found=found)
        .join(artist_of, on="item_id", how="left")
        .join(track_signals(own, cut), on=["uid", "item_id"], how="left")
        .join(like_signals(own), on=["uid", "item_id"], how="left")
        .join(artist_signals(own, cut), on=["uid", "artist_id"], how="left")
        .join(global_signals(past, cut), on="item_id", how="left")
        .join(user_signals(own, cut), on="uid", how="left")
        .with_columns(pl.col("liked_now").fill_null(0).cast(pl.Int8), pl.col(pl.Float64).cast(pl.Float32))
    )


def build_table(
    events: pl.DataFrame, artist_of: pl.DataFrame, start: int, found: pl.DataFrame | None = None
) -> pl.DataFrame:
    """Candidates, signals and labels for the 24 hours that begin at `start`."""
    cut = start - GAP
    past = events.filter(pl.col("timestamp") < cut)
    day = events.filter(pl.col("timestamp").is_between(start, start + DAY - 1))
    played = day.filter(IS_FULL).select("uid", "item_id").unique()
    liked = day.filter(IS_LIKE).select("uid", "item_id").unique()

    users = pl.concat([played, liked]).select("uid").unique().join(past, on="uid", how="semi")
    return (
        candidates_with_signals(past, users, artist_of, cut, found)
        .join(played.with_columns(pl.lit(1).alias("played")), on=["uid", "item_id"], how="left")
        .join(liked.with_columns(pl.lit(1).alias("liked")), on=["uid", "item_id"], how="left")
        .with_columns(pl.col("played", "liked").fill_null(0).cast(pl.Int8), pl.lit(start).alias("day_start"))
    )
