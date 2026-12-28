"""
Recommend papers from the titles of papers you already like.

    python scripts/recommend.py "Attention is All you Need" "Neural Collaborative Filtering"

Matches each title against the corpus, averages those papers' embeddings (mean-pool, which
beat the attention model in every evaluation), and searches the FAISS index. An offline demo.
Imports faiss and numpy only, never torch.

By default it uses the co-trained index, the best embedding space in the repo. Build it once:
    python scripts/retrieval/build_faiss_index.py --matrix paper_matrix_cotrained.npy \
        --out paper_index_cotrained.faiss
"""

import argparse
import os
import sys

import faiss
import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.environ.get("RPR_DATA_DIR", os.path.join(REPO_ROOT, "data", "training_data"))


def find_paper(title: str, corpus: pd.DataFrame) -> int | None:
    """Corpus row for a title: exact match first, then substring; most cited wins."""
    titles, want = corpus["title"].fillna("").str.lower(), title.strip().lower()
    if not want:
        return None
    hits = corpus[titles == want]
    if hits.empty:
        hits = corpus[titles.str.contains(want, regex=False)]
    return None if hits.empty else int(hits["citationCount"].fillna(0).idxmax())


def recommend(index: faiss.Index, rows: list[int], k: int = 10) -> list[tuple[int, float]]:
    """Top-k (row, cosine) for the average of the seed papers, seeds excluded."""
    seeds = np.stack([index.reconstruct(r) for r in rows])
    if not np.allclose(np.linalg.norm(seeds, axis=1), 1.0, atol=1e-3):
        raise ValueError("index vectors are not unit-norm: rebuild it with build_faiss_index.py")
    query = seeds.mean(axis=0, keepdims=True)
    query /= np.linalg.norm(query)
    dist, found = index.search(query.astype("float32"), k + len(set(rows)))
    # for unit vectors, squared L2 distance = 2 - 2 * cosine
    out = [(int(r), 1.0 - float(d) / 2.0) for r, d in zip(found[0], dist[0]) if r >= 0 and r not in rows]
    return out[:k]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("titles", nargs="+", help="titles of papers you like")
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("--index", default="paper_index_cotrained.faiss", help="file name inside the data folder")
    args = ap.parse_args()

    index_path = os.path.join(BASE, args.index)
    if not os.path.exists(index_path):
        sys.exit(f"{index_path} not found. Build it first (see --help).")
    index = faiss.read_index(index_path)
    paper_ids = np.load(os.path.splitext(index_path)[0] + "_ids.npy", allow_pickle=True).astype(str)
    corpus = pd.read_parquet(os.path.join(BASE, "cleaned_corpus.parquet"),
                             columns=["paperId", "title", "year", "citationCount"])
    corpus = corpus.set_index(corpus["paperId"].astype(str)).reindex(paper_ids).reset_index(drop=True)

    rows = []
    for title in args.titles:
        row = find_paper(title, corpus)
        if row is None:
            print(f"not in the corpus, skipped: {title}")
        elif row not in rows:
            rows.append(row)
            print(f"seed: {corpus.at[row, 'title']}")
    if not rows:
        sys.exit("None of those titles are in the corpus.")

    print()
    for i, (row, cos) in enumerate(recommend(index, rows, args.k), 1):
        year = corpus.at[row, "year"]
        print(f"{i:>2}. {corpus.at[row, 'title']} ({'n.d.' if pd.isna(year) else int(year)})  cos={cos:.3f}")


if __name__ == "__main__":
    main()
