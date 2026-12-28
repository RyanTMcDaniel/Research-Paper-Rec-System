"""
Experiment 5 (ABLATION.md): does the model's gap to mean-pool change with history length?

The first run used 4,000 users and seemed to show the gap widening from length 3 to 5. Its
95% interval on that change included zero, and on 20,000 users the change disappears. This
version prints the interval so the mistake cannot repeat.

    python scripts/eval/eval_by_histlen.py [--users 20000] [--cotrained]

TORCH ONLY.
"""

import argparse
import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from scripts.eval import evaluate as ev  # noqa: E402
from scripts.eval import retrieval as rt  # noqa: E402


def slope_ci(diff: np.ndarray, length: np.ndarray, chain: np.ndarray, n_boot: int = 2000, seed: int = 0
             ) -> tuple[float, float, float]:
    """(gap at length 5) - (gap at length 3), with a chain-level bootstrap interval."""
    _, inv = np.unique(chain, return_inverse=True)
    n = inv.max() + 1
    parts = {L: (np.bincount(inv, diff * (length == L), n), np.bincount(inv, length == L, n)) for L in (3, 5)}

    def change(w: np.ndarray) -> float:
        gap = {L: (w @ tot) / (w @ cnt) for L, (tot, cnt) in parts.items()}
        return gap[5] - gap[3]

    rng = np.random.default_rng(seed)
    boots = [change(np.bincount(rng.integers(0, n, n), minlength=n)) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return change(np.ones(n)), float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--users", type=int, default=ev.N_EVAL_USERS)
    ap.add_argument("--cotrained", action="store_true")
    args = ap.parse_args()

    paper_ids = np.load(ev.IDS_PATH, allow_pickle=True).astype(str)
    test = rt.sample_examples(rt.load_examples(ev.HISTORIES, paper_ids, "test"), args.users)
    ranks = ev.score_towers(test, ev.COTRAINED_MATRIX if args.cotrained else ev.MATRIX_PATH,
                            ev.COTRAINED_CKPT if args.cotrained else ev.CKPT_PATH)
    model, mp = rt.recall(ranks["model"]), rt.recall(ranks["meanpool"])
    diff = model - mp

    print(f"{'histlen':>7}{'n':>8}{'model':>9}{'meanpool':>10}{'gap':>9}{'95% CI':>22}")
    for L in sorted(np.unique(test.length)):
        m = test.length == L
        lo, hi = rt.cluster_ci(diff[m], test.chain[m])
        print(f"{L:>7}{m.sum():>8}{model[m].mean():>9.4f}{mp[m].mean():>10.4f}{diff[m].mean():>+9.4f}"
              f"{f'[{lo:+.4f}, {hi:+.4f}]':>22}")

    change, lo, hi = slope_ci(diff, test.length, test.chain)
    print(f"\ngap(len 5) - gap(len 3) = {change:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")
    print("Interval includes zero: no evidence that length changes the gap." if lo <= 0 <= hi
          else "Interval excludes zero: the gap changes with length.")


if __name__ == "__main__":
    main()
