# Research Paper Recommender

[![tests](https://github.com/RyanTMcDaniel/Research-Paper-Rec-System/actions/workflows/tests.yml/badge.svg)](https://github.com/RyanTMcDaniel/Research-Paper-Rec-System/actions/workflows/tests.yml)

Given 3 to 5 papers someone has read, recommend the next one from a library of 253,703
CS-focused papers. I built a two-tower retrieval model (frozen SciBERT for papers, a small
self-attention encoder for the reader) and trained it on 4.1M examples made from real citation
patterns.

**It lost to averaging the same embeddings.** I tested the explanations one at a time, found two
bugs in my own system along the way, and more than doubled the model's recall by training both
towers together. It still loses to the average.

![Main benchmark](figures/main_eval.png)

## Results

Offline evaluation on 20,000 test users drawn from 5,961 citation chains. One held-out paper per
user, ranked against all 253,703 papers.

| Method | Recall@10 | 95% interval | NDCG@10 |
|---|---|---|---|
| Mean-pool, co-trained embeddings | **0.0432** | 0.0399 to 0.0462 | 0.0217 |
| Attention, both towers co-trained | 0.0310 | 0.0283 to 0.0336 | 0.0155 |
| Mean-pool, original embeddings | 0.0213 | 0.0192 to 0.0234 | 0.0110 |
| Attention, original model | 0.0134 | 0.0117 to 0.0151 | 0.0069 |
| Popularity | 0.0075 | 0.0062 to 0.0088 | 0.0040 |
| Random | 0.0001 | | 0.0000 |

<sub>Source: `scripts/eval/evaluate.py`, with `--cotrained` for the co-trained rows. Intervals
resample whole citation chains.</sub>

## How it works

```mermaid
flowchart LR
    A["Semantic Scholar API"] --> B["253,703 papers<br/>citation chains"]
    B --> C["frozen SciBERT, 768-d<br/>projection to 256-d<br/>(computed once and cached)"]
    B --> D["reading histories<br/>3 to 5 papers + next paper"]
    C --> E["user tower<br/>self-attention, pool, project"]
    D --> E
    C --> F["exact nearest-neighbour search"]
    E --> F --> G["top 10 papers"]
```

- **Histories are synthetic.** They are sliding windows over papers that were cited together, not
  real reading logs.
- **Splits are by chain.** Every window from a citation chain lands in one split, ordered by chain
  year. A script checks that no chain spans two splits.
- **Paper embeddings are cached.** Running SciBERT once per paper, not once per training step,
  took a projected ~218 hours per epoch down to under 10 minutes.

## What I learned

- **Attention did learn something.** The trained model scores 0.0143 against 0.0001 for a
  random-init copy (3,000 users), and its attention weights are not uniform.
- **The paper tower was never trained.** Its projection was random. Training both towers together
  took attention from 0.0134 to 0.0310, but lifted the average as well.
- **I had to retract my favourite result.** On 4,000 users the gap seemed to widen with history
  length. On 20,000 users the change is +0.0001, interval −0.0057 to +0.0056.
- **The FAISS index was silently wrong.** It held unnormalized vectors and agreed with the
  evaluation on 0.01% of results. It now agrees on 100%, and a script checks it.

The eight experiments are in [ABLATION.md](ABLATION.md). Architecture, data, engineering notes and
the script index are in [docs/DETAILS.md](docs/DETAILS.md).

## Running it

The tests need no data and run in seconds:

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements-test.txt
pytest
```

The data and checkpoints are too large for git, so a clean clone cannot run the evaluation. With
the artifacts in place (or `RPR_DATA_DIR` pointing at them):

```bash
pip install -r requirements.txt
python scripts/tests/check_data.py                   # corpus and split checks
python scripts/eval/evaluate.py                      # benchmark table
python scripts/retrieval/build_faiss_index.py        # index and latency
python scripts/retrieval/check_faiss_parity.py       # FAISS vs evaluation
python scripts/retrieval/build_faiss_index.py --matrix paper_matrix_cotrained.npy --out paper_index_cotrained.faiss
python scripts/recommend.py "Neural Collaborative Filtering"
```

## Limits

- No real users, no deployment and no online test.
- The reading histories are built from citation links, so this benchmark rewards citation signal. As
  a check, counting which papers appear together in training examples scores 0.0896 (0.0847 to
  0.0942). It uses the same signal that generated the test, so it shows the limits of the synthetic
  data, not a better recommender for real readers. See
  [ABLATION.md](ABLATION.md#a-check-on-the-data-co-citation).
- 37% of test examples contain a history-target pair that also occurs in training.
- The corpus is 74% computer science by primary field.
- The original training notebook is gone, so the first checkpoint cannot be reproduced exactly.
- Why attention loses is not proven. Short, single-topic synthetic histories are the leading
  explanation.
