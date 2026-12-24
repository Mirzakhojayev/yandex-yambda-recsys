"""Compare DecayPop, LightGBM, our model and the blend on the scored day, for all targets and for
new tracks only. With --final that is the test day, which may be scored only once."""
import sys

from yambda_rec.gentle import CPU_THREADS  # noqa: F401  first: limits CPU threads before polars loads

import numpy as np
import polars as pl

from yambda_rec.baselines import decay_pop
from yambda_rec.data import likes, listen_plus, load_events, split
from yambda_rec.evaluate import KS, build_targets, exclude_seen, new_tracks_only, num_items, report, top_100
from yambda_rec.stage import STAGE

TARGETS = {"Listen+": ("played", listen_plus, 2), "Like": ("liked", likes, 3)}  # score column, events, DecayPop hours
LGBM_SHARE = 0.25  # chosen on the validation day and confirmed on the day before it
OURS, LGBM, BLEND = "Our model", "LightGBM", "Our model + LightGBM"


def load_scores() -> pl.DataFrame:
    """One row per candidate with every model's score for both targets. Before blending, each model's
    scores are divided by their typical spread within one user's list, so the share means the same for both."""
    ours, lgbm = (pl.read_parquet(STAGE.found / f"scores_{m}.parquet") for m in ("ours", "lgbm"))
    table = ours.join(lgbm, on=["uid", "item_id"], how="inner", suffix="_lgbm", validate="1:1")
    assert len(table) == len(ours) == len(lgbm), "the two models scored different candidates"
    out = table.select("uid", "item_id")
    for column in ("played", "liked"):
        spread = table.group_by("uid").agg(pl.col(column, f"{column}_lgbm").cast(pl.Float64).var()).mean()
        a, b = (table[c].cast(pl.Float64) for c in (column, f"{column}_lgbm"))
        blend = (1 - LGBM_SHARE) * a / spread[column][0] ** 0.5 + LGBM_SHARE * b / spread[f"{column}_lgbm"][0] ** 0.5
        out = out.with_columns(a.alias(f"{OURS}/{column}"), b.alias(f"{LGBM}/{column}"), blend.alias(f"{BLEND}/{column}"))
    return out


def user_dcg(recs: dict, targets: dict, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Each user's DCG@k and the best DCG@k they could get (the paper's NDCG = sum / sum)."""
    discount = 1 / np.log2(np.arange(k) + 2)
    dcg = [sum(discount[i] for i, item in enumerate(recs[u][:k]) if item in wanted)
           for u, wanted in ((u, set(t)) for u, t in targets.items())]
    return np.array(dcg), np.array([discount[:len(t)].sum() for t in targets.values()])


def difference(a: dict, b: dict, targets: dict, k: int) -> dict:
    """NDCG@k of a minus b, with a 95% range from redrawing the users 1000 times."""
    (da, ideal), (db, _) = user_dcg(a, targets, k), user_dcg(b, targets, k)
    pick = np.random.default_rng(1).integers(0, len(ideal), (1000, len(ideal)))
    low, high = np.quantile((da - db)[pick].sum(1) / ideal[pick].sum(1), [0.025, 0.975])
    return {"difference": (da - db).sum() / ideal.sum(), "low": low, "high": high}


def main():
    if STAGE.name == "test" and STAGE.results.exists():
        sys.exit(f"{STAGE.results} already exists: the test day is scored only once")
    scores = load_scores()
    rows, differences = [], []
    for target, (column, pick, hours) in TARGETS.items():
        past, day = split(pick(load_events()), STAGE.start, STAGE.end)
        n_items = num_items(past)
        seen = past.select("uid", "item_id").join(scores.lazy().select("uid").unique(), on="uid", how="semi").unique()
        popular = decay_pop(past, hours, k=1000)
        for part in ("all", "new only"):
            new = part == "new only"
            table = scores.join(seen.collect(), on=["uid", "item_id"], how="anti") if new else scores
            targets = build_targets(new_tracks_only(day, past) if new else day)
            recs = {"DecayPop": {u: popular[:100] for u in targets}}
            if new:
                recs["DecayPop"] = exclude_seen({u: popular for u in targets}, _seen_sets(seen))
            for model in (LGBM, OURS, BLEND):
                recs[model] = top_100(table, table[f"{model}/{column}"], targets)
            rows += [{"target": target, "tracks": part} | report(m, r, targets, n_items) for m, r in recs.items()]
            differences += [
                {"target": target, "tracks": part, "models": f"{a} minus {b}", "k": k} | difference(recs[a], recs[b], targets, k)
                for a, b in ((OURS, LGBM), (BLEND, LGBM), (BLEND, OURS)) for k in KS
            ]
    rows, differences = pl.DataFrame(rows), pl.DataFrame(differences)
    STAGE.results.parent.mkdir(exist_ok=True)
    rows.write_csv(STAGE.results, float_precision=5)
    differences.write_csv(STAGE.results.with_stem(STAGE.results.stem + "_differences"), float_precision=5)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, fmt_str_lengths=60, float_precision=4, tbl_width_chars=200,
                   ascii_tables=True):
        print(rows, differences, sep="\n")


def _seen_sets(seen: pl.LazyFrame) -> dict[int, set[int]]:
    pairs = seen.group_by("uid").agg("item_id").collect()
    return {u: set(items) for u, items in zip(pairs["uid"].to_list(), pairs["item_id"].to_list())}


if __name__ == "__main__":
    main()
