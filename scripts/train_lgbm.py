"""LightGBM on the training tables: the score our own model has to beat."""
from pathlib import Path

import lightgbm as lgb
import polars as pl

from yambda_rec.data import VAL_END, VAL_START, likes, listen_plus, load_events, split
from yambda_rec.evaluate import build_targets, num_items, report

TABLES = Path(__file__).resolve().parents[1] / "data" / "processed" / "tables"
N_DAYS = 7
NOT_SIGNALS = ["uid", "item_id", "artist_id", "day_start", "played", "liked"]
PARAMS = {
    "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 200,
    "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "seed": 0, "verbosity": -1,
}


def to_matrix(table: pl.DataFrame, signals: list[str]):
    return table.select(pl.col(signals).cast(pl.Float32)).to_numpy()


def train_model(train: pl.DataFrame, signals: list[str], label: str, objective: str) -> lgb.Booster:
    group = None
    if objective == "lambdarank":
        # learns to order one user's list for one day, so users without a hit teach it nothing
        train = train.filter(pl.col(label).max().over("day_start", "uid") == 1).sort("day_start", "uid")
        group = train.group_by("day_start", "uid", maintain_order=True).len()["len"].to_numpy()
    data = lgb.Dataset(to_matrix(train, signals), train[label].to_numpy(), group=group, feature_name=signals)
    params = PARAMS | {"objective": objective, "lambdarank_truncation_level": 100}
    return lgb.train(params, data, num_boost_round=300)


def top_100(table: pl.DataFrame, scores, users) -> dict[int, list[int]]:
    best = (
        table.select("uid", "item_id").with_columns(pl.Series("score", scores))
        .sort(["uid", "score", "item_id"], descending=[False, True, False])
        .group_by("uid", maintain_order=True).head(100)
        .group_by("uid", maintain_order=True).agg("item_id")
    )
    recs = dict(zip(best["uid"].to_list(), best["item_id"].to_list()))
    return {uid: recs.get(uid, []) for uid in users}


def main():
    train = pl.concat([pl.read_parquet(TABLES / f"train_{k:02d}.parquet") for k in range(1, N_DAYS + 1)])
    val = pl.read_parquet(TABLES / "val.parquet")
    signals = [c for c in train.columns if c not in NOT_SIGNALS]
    x_val = to_matrix(val, signals)

    rows = []
    for name, label, pick, objective in (
        ("Listen+", "played", listen_plus, "binary"),
        ("Like", "liked", likes, "lambdarank"),
    ):
        model = train_model(train, signals, label, objective)
        past, day = split(pick(load_events()), VAL_START, VAL_END)
        targets = build_targets(day)
        recs = top_100(val, model.predict(x_val), targets)
        rows.append(report(f"LightGBM / {name} / validation", recs, targets, num_items(past)))
    with pl.Config(tbl_cols=-1, fmt_str_lengths=60, float_precision=4, tbl_width_chars=200):
        print(pl.DataFrame(rows))


if __name__ == "__main__":
    main()