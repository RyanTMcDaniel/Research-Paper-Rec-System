"""
Benchmark: Recall@10 and NDCG@10 for the attention model against five baselines.

  model       attention user tower
  meanpool    plain average of the history embeddings, no parameters
  cocite      co-citation counts from training examples, no neural network
  cocite<=Y   the same, using only training targets published by the training cutoff year
  popularity  most-cited papers for everyone
  random

Every Recall@10 has a 95% interval that resamples whole citation chains.

    python scripts/eval/evaluate.py                 # original towers, 20,000 test users
    python scripts/eval/evaluate.py --cotrained     # Experiment 8 towers
    python scripts/eval/evaluate.py --users 2000    # the original 2,000-user benchmark

TORCH ONLY -- faiss deliberately NOT imported (OpenMP crash on Apple Silicon).
Everything sits on the unit sphere, so L2 distance, cosine and dot product rank identically.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

# ---------- PATHS ----------
REPO_ROOT     = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from scripts.eval import retrieval as rt  # noqa: E402
from scripts.models.encoders import UserHistoryEncoder  # noqa: E402

BASE          = os.environ.get("RPR_DATA_DIR", os.path.join(REPO_ROOT, "data", "training_data"))
HISTORIES     = os.path.join(BASE, "histories.parquet")
CORPUS        = os.path.join(BASE, "cleaned_corpus.parquet")
MATRIX_PATH   = os.path.join(BASE, "paper_matrix.npy")
IDS_PATH      = os.path.join(BASE, "paper_ids.npy")
CKPT_PATH     = os.path.join(REPO_ROOT, "scripts", "models", "user_history_encoder_best.pt")
COTRAINED_MATRIX = os.path.join(BASE, "paper_matrix_cotrained.npy")
COTRAINED_CKPT   = os.path.join(REPO_ROOT, "scripts", "models", "user_tower_cotrained.pt")
EMBED_DIM     = 256
K             = 10
N_EVAL_USERS  = 20000
TRAIN_CUTOFF_YEAR = 2021   # latest chain year in the train split


# ---------- PER-USER HELPERS (used by the diagnostics) ----------
def recall_at_k(ranked_ids, relevant_id, k=10):
    """Single held-out item -> hit-rate@k: 1.0 if the true paper is in top-k."""
    return 1.0 if relevant_id in ranked_ids[:k] else 0.0


def ndcg_at_k(ranked_ids, relevant_id, k=10):
    """One relevant item: ideal DCG = 1, so NDCG = 1/log2(rank+2) if present."""
    topk = list(ranked_ids[:k])
    if relevant_id not in topk:
        return 0.0
    return 1.0 / np.log2(topk.index(relevant_id) + 2)


def topk_by_l2(query_vec, matrix_t, paper_ids, k, exclude_set_idx=None):
    """
    Top-k paper_ids for one query, excluding the user's own history rows.
    Both sides must be unit-norm: ascending L2 distance is then descending dot product,
    which is what this computes because it is much faster than cdist.
    """
    scores = matrix_t @ query_vec
    if exclude_set_idx:
        scores[list(exclude_set_idx)] = -float('inf')
    return [paper_ids[i] for i in torch.topk(scores, k).indices.tolist()]


def space_check(model, matrix_t, id_to_idx, paper_ids, histories_df):
    """
    Confirm the fingerprints and the paper vectors share one magnitude regime BEFORE trusting
    any Recall number. This is the check that caught the norm-18000 explosion.
    """
    print("\n--- space sanity check ---")
    paper_norms = torch.linalg.norm(matrix_t, dim=1)
    print(f"paper vec norm: mean={paper_norms.mean():.3f} std={paper_norms.std():.3f}  (want ~1.0)")

    sample = histories_df[histories_df['split'] == 'test'].sample(5, random_state=1)
    for _, row in sample.iterrows():
        hist = [str(x) for x in row['history_ids'] if str(x) in id_to_idx]
        if not hist:
            continue
        hv = matrix_t[[id_to_idx[x] for x in hist]]
        L = hv.shape[0]
        with torch.no_grad():
            fp, _ = model(hv.unsqueeze(0), torch.ones(1, L))
        fp = fp.squeeze(0)
        mp = F.normalize(hv.mean(0), p=2, dim=-1)
        d_fp = torch.cdist(fp.unsqueeze(0), matrix_t).min().item()
        d_mp = torch.cdist(mp.unsqueeze(0), matrix_t).min().item()
        print(f"  len {L}: model_norm={fp.norm():.3f} mp_norm={mp.norm():.3f} "
              f"| nearest-paper model={d_fp:.3f} meanpool={d_mp:.3f}")
    print("--- end sanity check ---\n")


# ---------- BENCHMARK ----------
def load_tower(ckpt_path: str) -> UserHistoryEncoder:
    tower = UserHistoryEncoder(embedding_dim=EMBED_DIM)
    tower.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    return tower.eval()


def score_towers(test: rt.Examples, matrix_path: str, ckpt_path: str) -> dict[str, np.ndarray]:
    """Ranks for the attention model and mean-pool, both inside one paper space."""
    matrix = rt.load_matrix(matrix_path)
    model_q = rt.tower_queries(test, matrix, load_tower(ckpt_path))
    assert torch.allclose(model_q.norm(dim=1), torch.ones(len(model_q)), atol=1e-3), \
        "user vectors are not unit-norm"
    return {"model": rt.dense_ranks(model_q, matrix, test),
            "meanpool": rt.dense_ranks(rt.meanpool_queries(test, matrix), matrix, test)}


def print_table(ranks: dict[str, np.ndarray], chain: np.ndarray) -> None:
    print(f"\n{'method':<14}{'Recall@10':>10}{'95% CI':>20}{'NDCG@10':>10}")
    print("-" * 54)
    for name, r in ranks.items():
        lo, hi = rt.cluster_ci(rt.recall(r, K), chain)
        print(f"{name:<14}{rt.recall(r, K).mean():>10.4f}{f'[{lo:.4f}, {hi:.4f}]':>20}"
              f"{rt.ndcg(r, K).mean():>10.4f}")


def print_gap(ranks: dict[str, np.ndarray], chain: np.ndarray) -> None:
    d = rt.recall(ranks["model"], K) - rt.recall(ranks["meanpool"], K)
    lo, hi = rt.cluster_ci(d, chain)
    print(f"\nmodel - meanpool: {d.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--users", type=int, default=N_EVAL_USERS, help="test users to sample (0 = all)")
    ap.add_argument("--cotrained", action="store_true", help="evaluate the Experiment 8 towers")
    args = ap.parse_args()

    paper_ids = np.load(IDS_PATH, allow_pickle=True).astype(str)
    test = rt.sample_examples(rt.load_examples(HISTORIES, paper_ids, "test"), args.users)
    print(f"evaluating {len(test):,} test users from {len(np.unique(test.chain)):,} citation chains")

    ranks = score_towers(test, COTRAINED_MATRIX if args.cotrained else MATRIX_PATH,
                         COTRAINED_CKPT if args.cotrained else CKPT_PATH)

    train = rt.load_examples(HISTORIES, paper_ids, "train")
    ranks["cocite"] = rt.cocitation_ranks(rt.cocitation_matrix(train, len(paper_ids)), test)
    ranks[f"cocite<={TRAIN_CUTOFF_YEAR}"] = rt.cocitation_ranks(
        rt.cocitation_matrix(train, len(paper_ids), TRAIN_CUTOFF_YEAR), test)

    corpus = pd.read_parquet(CORPUS, columns=["paperId", "citationCount"])
    cites = corpus.set_index(corpus["paperId"].astype(str))["citationCount"].reindex(paper_ids)
    ranks["popularity"] = rt.popularity_ranks(cites.fillna(0).to_numpy(), test)
    ranks["random"] = np.random.default_rng(42).integers(0, len(paper_ids), len(test))

    print_table(ranks, test.chain)
    print_gap(ranks, test.chain)


if __name__ == "__main__":
    main()
