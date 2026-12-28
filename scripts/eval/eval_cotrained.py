"""
Experiment 8 (ABLATION.md): the co-trained towers against mean-pool on the full index.

  index  = paper_matrix_cotrained.npy  (co-trained projection of all papers)
  query  = cotrained_user_tower( normalize(index[history]) )

The only judge of success is full-index Recall@10 / NDCG@10, not the training loss
(semi-hard negatives make that loss an unreliable proxy by design).

Same as `evaluate.py --cotrained`, but skips the co-citation, popularity and random rows.
Torch only, never FAISS.
"""

import argparse
import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from scripts.eval import evaluate as ev  # noqa: E402
from scripts.eval import retrieval as rt  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--users", type=int, default=ev.N_EVAL_USERS)
    args = ap.parse_args()

    paper_ids = np.load(ev.IDS_PATH, allow_pickle=True).astype(str)
    test = rt.sample_examples(rt.load_examples(ev.HISTORIES, paper_ids, "test"), args.users)
    print(f"evaluating {len(test):,} test users in the co-trained space")
    ranks = ev.score_towers(test, ev.COTRAINED_MATRIX, ev.COTRAINED_CKPT)
    ev.print_table(ranks, test.chain)
    ev.print_gap(ranks, test.chain)


if __name__ == "__main__":
    main()
