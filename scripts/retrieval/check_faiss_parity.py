"""
Prove the FAISS index returns the same papers as the offline eval, using real model queries.

torch and faiss cannot share a process on Apple Silicon, so this runs itself twice:
  export   (torch)  build user vectors and the eval's own top-10 lists
  compare  (faiss)  search the index with those vectors and compare the lists

    python scripts/retrieval/check_faiss_parity.py [--index paper_index.faiss] [--cotrained]

Exits non-zero if fewer than 99.9% of the retrieved papers match.
"""

import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
BASE = os.environ.get("RPR_DATA_DIR", os.path.join(REPO_ROOT, "data", "training_data"))
K, K_WIDE = 10, 15   # 5 spare results so the user's own papers can be filtered out


def export(path: str, users: int, cotrained: bool) -> None:
    import torch

    from scripts.eval import evaluate as ev
    from scripts.eval import retrieval as rt

    paper_ids = np.load(ev.IDS_PATH, allow_pickle=True).astype(str)
    test = rt.sample_examples(rt.load_examples(ev.HISTORIES, paper_ids, "test"), users)
    matrix = rt.load_matrix(ev.COTRAINED_MATRIX if cotrained else ev.MATRIX_PATH)
    tower = ev.load_tower(ev.COTRAINED_CKPT if cotrained else ev.CKPT_PATH)
    q = rt.tower_queries(test, matrix, tower)
    tops = []
    for s in range(0, len(q), 512):
        scores = q[s:s + 512] @ matrix.T
        h = torch.from_numpy(test.history[s:s + 512])
        r, c = torch.where(h >= 0)
        scores[r, h[r, c]] = -float("inf")
        tops.append(torch.topk(scores, K).indices)
    np.savez(path, q=q.numpy(), top=torch.cat(tops).numpy(), hist=test.history, pos=test.positive)


def compare(path: str, index_name: str) -> None:
    import faiss

    d = np.load(path)
    index = faiss.read_index(os.path.join(BASE, index_name))
    _, rows = index.search(d["q"].astype("float32"), K_WIDE)
    got = [[x for x in row if x not in set(h)][:K] for row, h in zip(rows, d["hist"])]
    same = np.mean([len(set(g) & set(t)) / K for g, t in zip(got, d["top"])])
    faiss_recall = np.mean([p in g for p, g in zip(d["pos"], got)])
    eval_recall = np.mean([p in t for p, t in zip(d["pos"], d["top"])])
    print(f"{len(got):,} user queries | same papers in the top {K}: {same:.2%}")
    print(f"Recall@{K}: eval {eval_recall:.4f} | FAISS {faiss_recall:.4f}")
    if same < 0.999:
        sys.exit("FAIL: the index does not match the eval. Rebuild it with build_faiss_index.py.")
    print("PASS")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default="paper_index.faiss")
    ap.add_argument("--users", type=int, default=20000)
    ap.add_argument("--cotrained", action="store_true")
    ap.add_argument("--stage", choices=["export", "compare"], help=argparse.SUPPRESS)
    ap.add_argument("--path", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.stage == "export":
        return export(args.path, args.users, args.cotrained)
    if args.stage == "compare":
        return compare(args.path, args.index)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "queries.npz")
        for stage in ("export", "compare"):
            code = subprocess.run([sys.executable, os.path.abspath(__file__), "--stage", stage, "--path", path,
                                   *sys.argv[1:]]).returncode
            if code:
                sys.exit(code)


if __name__ == "__main__":
    main()
