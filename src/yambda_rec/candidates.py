"""Candidate tracks for every user on one target day. Only events before `cut` are used."""
import polars as pl

from yambda_rec.data import DAY, LISTEN_THRESHOLD

HOUR = 60 * 60


def decayed(cut: int, hours: float) -> pl.Expr:
    """Number of events, where an event's weight shrinks by 10% for every `hours` of age."""
    age_hours = (cut - pl.col("timestamp").cast(pl.Int64)) / HOUR
    return pl.lit(0.9).pow(age_hours / hours).sum()


def top_per_user(scores: pl.DataFrame, k: int) -> pl.DataFrame:
    return (
        scores.sort(["uid", "score", "item_id"], descending=[False, True, False])
        .group_by("uid", maintain_order=True)
        .head(k)
        .select("uid", "item_id")
    )


def popular_tracks(source, users, heard, cut, hours, k):
    """The globally hottest tracks, minus the ones each user has already heard."""
    top = source.group_by("item_id").agg(decayed(cut, hours).alias("score"))
    top = top.sort(["score", "item_id"], descending=[True, False]).head(5 * k)
    unheard = users.join(top, how="cross").join(heard, on=["uid", "item_id"], how="anti")
    return top_per_user(unheard, k)


def artist_tracks(full_plays, own_full_plays, artist_of, heard, cut, k):
    """Popular unheard tracks by the artists each user plays most."""
    hot = (
        full_plays.filter(pl.col("timestamp") >= cut - 30 * DAY)
        .group_by("item_id").agg(decayed(cut, 168).alias("popularity"))
        .join(artist_of, on="item_id")
        .sort(["artist_id", "popularity", "item_id"], descending=[False, True, False])
        .group_by("artist_id", maintain_order=True).head(50)
    )
    favourite = (
        own_full_plays.join(artist_of, on="item_id")
        .group_by("uid", "artist_id").agg(decayed(cut, 168).alias("affinity"))
        .sort(["uid", "affinity", "artist_id"], descending=[False, True, False])
        .group_by("uid", maintain_order=True).head(100)
    )
    best = []
    for part in range(8):  # an eighth of the users at a time: the join is tens of millions of rows
        scores = (
            favourite.filter(pl.col("uid") % 8 == part).join(hot, on="artist_id")
            .join(heard.filter(pl.col("uid") % 8 == part), on=["uid", "item_id"], how="anti")
            .with_columns((pl.col("affinity") * pl.col("popularity")).alias("score"))
        )
        best.append(top_per_user(scores, k))
    return pl.concat(best)


def build_candidates(
    events: pl.DataFrame, users: pl.DataFrame, artist_of: pl.DataFrame, cut: int,
    known_k: int = 1500, popular_k: int = 200, artist_k: int = 300, found: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """One row per (user, candidate track): uid, item_id, known (did the user ever play it?).
    `found` = extra unheard tracks per user, e.g. from the encoder's catalog search."""
    listen = (pl.col("event_type") == "listen") & (pl.col("timestamp") < cut)
    full = listen & (pl.col("played_ratio_pct") >= LISTEN_THRESHOLD)
    like = (pl.col("event_type") == "like") & (pl.col("timestamp") < cut)
    columns = ["uid", "item_id", "timestamp"]  # nothing else: these tables have tens of millions of rows
    own = events.lazy().filter(listen).select(columns).join(users.lazy(), on="uid", how="semi").collect()
    full_plays = events.lazy().filter(full).select(columns).collect()
    likes = events.lazy().filter(like).select(columns).collect()
    own_full_plays = full_plays.join(users, on="uid", how="semi")
    scores = pl.concat([  # an eighth of the users at a time, to keep RAM use low
        own.filter(pl.col("uid") % 8 == part).group_by("uid", "item_id").agg(decayed(cut, 72).alias("score"))
        for part in range(8)
    ])
    heard = scores.select("uid", "item_id")
    known = top_per_user(scores, known_k)
    del own, scores
    new = pl.concat([
        popular_tracks(full_plays, users, heard, cut, hours=2, k=popular_k),
        popular_tracks(likes, users, heard, cut, hours=3, k=popular_k),
        artist_tracks(full_plays, own_full_plays, artist_of, heard, cut, k=artist_k),
        *([] if found is None else [found.select("uid", "item_id")]),
    ]).unique()
    return pl.concat([
        known.with_columns(pl.lit(True).alias("known")),
        new.with_columns(pl.lit(False).alias("known")),
    ]).sort("uid", "item_id")