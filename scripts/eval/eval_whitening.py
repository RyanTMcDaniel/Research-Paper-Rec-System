"""
Anisotropy ablation (README): remove the top-k principal components from the paper vectors,
apply the same transform to the finished user vectors, and re-evaluate.

    python scripts/eval/eval_whitening.py [--users 20000]

k is reported for every value tried. Picking the best k on test users is optimistic, so treat
the peak as a diagnostic, not as a benchmark result. Torch only.
"""

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from scripts.eval import evaluate as ev  # noqa: E402
from scripts.eval import retrieval as rt  # noqa: E402

K_LEVELS = (0, 1, 2, 5, 10)


def principal_axes(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """(mean, axes sorted by variance, variance share per axis)."""
    mean = matrix.mean(dim=0, keepdim=True)
    centered = matrix - mean
    eigval, eigvec = torch.linalg.eigh(centered.T @ centered / len(matrix))
    return mean, eigvec.flip(1), (eigval.flip(0) / eigval.sum()).numpy()


def strip(x: torch.Tensor, mean: torch.Tensor, axes: torch.Tensor, k: int) -> torch.Tensor:
    """Center, project out the top-k axes, renormalize. k=0 leaves x untouched."""
    if k == 0:
        return x
    x, top = x - mean, axes[:, :k]
    return F.normalize(x - (x @ top) @ top.T, p=2, dim=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--users", type=int, default=ev.N_EVAL_USERS)
    args = ap.parse_args()

    paper_ids = np.load(ev.IDS_PATH, allow_pickle=True).astype(str)
    test = rt.sample_examples(rt.load_examples(ev.HISTORIES, paper_ids, "test"), args.users)
    base, tower = rt.load_matrix(ev.MATRIX_PATH), ev.load_tower(ev.CKPT_PATH)
    print(f"{len(test):,} test users")
    mean, axes, share = principal_axes(base)
    print(f"variance in top 1 / top 2 components: {share[0]:.1%} / {share[:2].sum():.1%}")
    queries = {"model": rt.tower_queries(test, base, tower), "meanpool": rt.meanpool_queries(test, base)}
    for k in K_LEVELS:
        space, out = strip(base, mean, axes, k), []
        for name, q in queries.items():
            r = rt.recall(rt.dense_ranks(strip(q, mean, axes, k), space, test))
            lo, hi = rt.cluster_ci(r, test.chain)
            out.append(f"{name} {r.mean():.4f} [{lo:.4f}, {hi:.4f}]")
        print(f"k={k:<3} " + "   ".join(out), flush=True)


if __name__ == "__main__":
    main()
