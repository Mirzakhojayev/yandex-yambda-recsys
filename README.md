# Music recommender on Yambda-50M

A music recommender built around our own neural model, trained on
[Yambda-50M](https://huggingface.co/datasets/yandex/yambda), Yandex Music's public dataset of 10,000 users,
934,000 tracks and about 47 million events.

**Trained model:** [huggingface.co/mirzakhojayev/yambda-recsys](https://huggingface.co/mirzakhojayev/yambda-recsys)

## Results

NDCG@10 on the test day, which was scored once, after every choice had been made on earlier days:

| | DecayPop | LightGBM | Our model | **Our model + LightGBM** |
|---|---|---|---|---|
| Listen+ (at least half the track played) | 0.0260 | 0.2639 | 0.2594 | **0.2682** |
| Listen+, only tracks new to the user | 0.0193 | 0.0636 | 0.0710 | **0.0718** |
| Like | 0.0180 | 0.0404 | 0.0377 | **0.0436** |

- **Our model is best at finding new music:** it beats LightGBM by 12% there, a statistically clear gain.
- **On all Listen+ targets it is slightly behind LightGBM** (by 1.7%). Blending the two beats LightGBM alone.
- **On Likes the two are too close to call,** and the blend's gain at @10 is not statistically clear.
- **For comparison on Listen+:** the best baseline in the [Yambda paper](https://arxiv.org/abs/2505.22238),
  ItemKNN, reaches 0.0781, and the best published result we found is 0.1058
  ([arXiv:2612.07549](https://arxiv.org/abs/2612.07549)). About two thirds of Listen+ targets are tracks the user
  has played before, so much of the gap probably comes from predicting replays. That is why we also report new
  tracks separately.

Recall, coverage and the @100 numbers are in [results/test.csv](results/test.csv), and the 95% intervals are in
[results/test_differences.csv](results/test_differences.csv).

## How it works

```mermaid
flowchart LR
    A[Last 200 plays] --> B[Listening encoder]
    B --> C[500 unheard tracks<br>closest to the user's taste]
    D[Tracks the user knows,<br>popular tracks,<br>favourite artists] --> E[Candidates<br>with 24 signals]
    C --> E
    B --> F[Neural scorer]
    E --> F
    E --> G[LightGBM]
    F -->|75%| H[Final ranking]
    G -->|25%| H
```

1. **Listening encoder.** A small causal transformer reads the user's recent plays and produces a taste vector.
   It learns to predict the next track the user really listens to, and whether they will finish it, so skipped
   tracks don't count as good recommendations.
2. **Candidates.** Tracks the user already knows are combined with new ones: popular tracks, tracks by favourite
   artists, and the encoder's own discoveries from the whole catalog.
3. **Scorer.** A neural network combines the taste match with 24 signals, such as how often and how recently the
   user played the track. We train it three times and average the scores.
4. **Blend.** LightGBM is trained on the same candidates and signals, two of which come from the encoder. It is
   both the bar to beat and a quarter of the final score.

## Try it

Requires Python 3.11+ and about 6 GB of free memory. A GPU is optional.

```bash
git clone https://github.com/Mirzakhojayev/yandex-yambda-recsys
cd yandex-yambda-recsys
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1    Linux/macOS: source .venv/bin/activate
pip install -e .

python scripts/download_data.py    # the dataset, into data/raw/
python scripts/recommend.py --model mirzakhojayev/yambda-recsys --uid 100 --new-only
```

This prints ten tracks user 100 has never played, best first. Track and user IDs in Yambda are anonymous, so the
model can't recommend songs by name.

## Train it yourself

We trained on a laptop GPU. For us the full run took about two hours. For GPU training, install the CUDA build of PyTorch first:
`pip install torch --index-url https://download.pytorch.org/whl/cu128`

Run these in order:

```bash
python scripts/build_sequences.py       # each user's recent plays, and the track catalog
python scripts/pretrain_encoder.py      # the listening encoder; continues from the last epoch if stopped
python scripts/build_found_tables.py    # candidates and signals
python scripts/train_model.py           # the neural scorer
python scripts/train_lgbm.py            # LightGBM
python scripts/score.py                 # results table
```

As written, this works towards the validation day. Add `--final` to every command for the test day.
`score.py --final` refuses to run if `results/test.csv` exists, so that the test day is scored only once; to
reproduce our test numbers, move that file away first.

## Evaluation

We follow the paper's protocol, with constants from its official benchmark code:

- **Split by time.** The test day is the last 24 hours of the data. Training stops 30 minutes before it, at the
  same moment for every user. The validation day is the day before, with the same gap.
- **No peeking.** Every signal uses only events from before the day being predicted. The encoder sees only events
  from before the earliest day the scorer is trained on.
- **Metric formulas.** The paper's tables and its published code calculate NDCG and Recall slightly differently.
  With the paper's formulas, our MostPop and DecayPop match its tables exactly, so we use those.
  `metrics.evaluate(..., paper_compat=False)` gives the versions from the published code.
- **New tracks only.** Most Listen+ targets are tracks the user has already played, so the standard protocol
  mostly measures how well a model predicts replays. This extra evaluation drops those tracks from both the
  targets and the recommendations.

## Project layout

```
src/yambda_rec/
    model.py        the listening encoder and the neural scorer
    discovery.py    searches the whole catalog for tracks that fit a user's taste
    candidates.py   known, popular and favourite-artist candidates
    signals.py      the signals for every candidate
    release.py      loads the published model and makes recommendations
    metrics.py      NDCG, Recall and Coverage
    stage.py        dates and folders for the validation and test runs
scripts/            download, training, scoring and the recommend.py example
results/            test-day results
tests/              unit tests: pip install -e ".[dev]", then pytest
```

`scripts/run_baselines.py` tunes and scores the simple popularity baselines.

## License and references

The code and the trained model are released under the [Apache License 2.0](LICENSE).

- Ploshkin et al., *Yambda-5B — A Large-Scale Multi-modal Dataset for Ranking and Retrieval*, 2025.
  [arXiv:2505.22238](https://arxiv.org/abs/2505.22238)
- Dataset and official benchmark code:
  [huggingface.co/datasets/yandex/yambda](https://huggingface.co/datasets/yandex/yambda) (Apache 2.0)
