"""LightGBM on the same tables as our model: the bar to beat, and a quarter of the blend."""
from yambda_rec.gentle import CPU_THREADS  # first: limits CPU threads before polars loads

import lightgbm as lgb
import numpy as np
import polars as pl

from yambda_rec.stage import STAGE

NOT_SIGNALS = ["uid", "item_id", "artist_id", "day_start", "played", "liked"]
OBJECTIVES = {"played": "binary", "liked": "lambdarank"}
PARAMS = {
    "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 200, "feature_fraction": 0.8,
    "bagging_fraction": 0.8, "bagging_freq": 1, "seed": 0, "verbosity": -1, "num_threads": int(CPU_THREADS),
}
PIECE = 1_000_000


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


def main():
    train = pl.concat([pl.read_parquet(STAGE.found / f"{name}.parquet") for name in STAGE.train_days])
    signals = [c for c in train.columns if c not in NOT_SIGNALS]
    models = {label: train_model(train, signals, label, objective) for label, objective in OBJECTIVES.items()}
    del train
    STAGE.models.mkdir(parents=True, exist_ok=True)
    for label, model in models.items():
        model.save_model(STAGE.models / f"lgbm_{label}.txt")
    print("trained", flush=True)

    day = pl.scan_parquet(STAGE.found / f"{STAGE.name}.parquet")
    keys = day.select("uid", "item_id").collect()
    scores = {label: [] for label in models}
    for i in range(0, len(keys), PIECE):  # in pieces, to keep RAM use low
        x = to_matrix(day.slice(i, PIECE).select(signals).collect(), signals)
        for label, model in models.items():
            scores[label].append(model.predict(x, raw_score=True).astype(np.float32))
    keys.with_columns(pl.Series(label, np.concatenate(s)) for label, s in scores.items()) \
        .write_parquet(STAGE.found / "scores_lgbm.parquet")
    print("scores saved", flush=True)


if __name__ == "__main__":
    main()
