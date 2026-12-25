"""Recommend tracks to one Yambda user with the published model.

python scripts/recommend.py --model models/release --uid 100 [--new-only] [--target liked]"""
import argparse

from yambda_rec.gentle import CPU_THREADS  # noqa: F401  first: limits CPU threads before polars and torch load

import polars as pl
import torch

from yambda_rec.catalog import load_mappings
from yambda_rec.data import load_events
from yambda_rec.release import load_release, score_users, top

COLUMNS = ["uid", "item_id", "timestamp", "event_type", "played_ratio_pct", "is_organic"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="a folder, or a Hugging Face repository name")
    parser.add_argument("--uid", type=int, required=True)
    parser.add_argument("--target", choices=["played", "liked"], default="played")
    parser.add_argument("--new-only", action="store_true", help="only tracks this user has never played")
    parser.add_argument("-k", type=int, default=10)
    args = parser.parse_args()

    release = load_release(args.model, "cuda" if torch.cuda.is_available() else "cpu")
    cut = release.config["cut"]  # the model's "now": the end of its training data
    events = load_events().filter(pl.col("timestamp") < cut).select(COLUMNS).collect()
    artist_of = load_mappings()[0].group_by("item_id").agg(pl.col("artist_id").min()).collect()
    scores = score_users(release, events, artist_of, [args.uid], cut)
    with pl.Config(tbl_rows=-1, ascii_tables=True):
        print(top(scores, args.target, args.k, args.new_only))


if __name__ == "__main__":
    main()
