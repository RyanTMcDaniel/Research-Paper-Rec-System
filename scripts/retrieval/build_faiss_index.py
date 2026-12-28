"""
Step 2 of 2: build the FAISS flat L2 index, verify it, and time it.

Imports faiss + numpy ONLY -- no torch. torch and faiss each bundle their own OpenMP runtime,
and loading both in one process hard-crashes Python on Apple Silicon. Run
convert_cache_to_npy.py first to produce the .npy inputs.

Vectors are L2-normalized before indexing. The user tower outputs unit vectors, and only when
both sides are unit-norm does L2 distance rank papers the way the offline eval does. An earlier
version indexed raw vectors (norm ~4.2), which makes user queries return essentially nothing
useful. check_faiss_parity.py proves the index and the eval agree.

    python scripts/retrieval/build_faiss_index.py
    python scripts/retrieval/build_faiss_index.py --matrix paper_matrix_cotrained.npy \
        --out paper_index_cotrained.faiss
"""

import argparse
import os
import time

import faiss
import numpy as np

REPO_ROOT   = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE        = os.environ.get("RPR_DATA_DIR", os.path.join(REPO_ROOT, "data", "training_data"))
IDS_PATH    = os.path.join(BASE, "paper_ids.npy")
EMBED_DIM   = 256


def load_embeddings(matrix_path: str, ids_path: str) -> tuple[np.ndarray, np.ndarray]:
    """matrix[i] is the embedding for paper_ids[i]; a FAISS row number maps back through that."""
    matrix = np.load(matrix_path).astype("float32")  # FAISS requires float32
    paper_ids = np.load(ids_path, allow_pickle=True)
    assert matrix.shape[1] == EMBED_DIM, f"expected dim {EMBED_DIM}, got {matrix.shape[1]}"
    assert not np.isnan(matrix).any(), "NaN in embeddings -- do not index a corrupt matrix"
    assert matrix.shape[0] == len(paper_ids), "matrix rows and id count must match"
    return matrix, paper_ids


def build_index(matrix: np.ndarray) -> faiss.IndexFlatL2:
    """Exact search over unit-normalized vectors. Leaves the caller's matrix unchanged."""
    unit = matrix / np.clip(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-9, None)
    index = faiss.IndexFlatL2(matrix.shape[1])
    index.add(unit.astype("float32"))
    return index


def sanity_check(index: faiss.IndexFlatL2, paper_ids: np.ndarray, k: int = 5) -> None:
    """Stored vectors are unit-norm, and a paper's nearest neighbor is itself."""
    query = index.reconstruct(0)[None]
    assert abs(np.linalg.norm(query) - 1.0) < 1e-3, "index vectors are not unit-norm"
    distances, rows = index.search(query, k)
    assert rows[0][0] == 0, "self should be the nearest neighbor -- index is wrong"
    assert distances[0][0] < 1e-3, f"self-distance should be ~0, got {distances[0][0]}"
    print(f"PASS: unit-norm vectors, and paper {paper_ids[0]} is its own nearest neighbor")


def time_queries(index: faiss.IndexFlatL2, n: int = 100, k: int = 10, seed: int = 0) -> None:
    rows = np.random.default_rng(seed).choice(index.ntotal, size=n, replace=False)
    ms = []
    for row in rows:
        q = index.reconstruct(int(row))[None]
        t0 = time.perf_counter()
        index.search(q, k)
        ms.append((time.perf_counter() - t0) * 1000)
    print(f"single-query search (k={k}, {n} queries): mean {np.mean(ms):.2f} ms, "
          f"p95 {np.percentile(ms, 95):.2f} ms")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matrix", default="paper_matrix.npy", help="file name inside the data folder")
    ap.add_argument("--out", default="paper_index.faiss", help="file name inside the data folder")
    args = ap.parse_args()

    matrix, paper_ids = load_embeddings(os.path.join(BASE, args.matrix), IDS_PATH)
    print(f"loaded {matrix.shape[0]:,} vectors, dim {matrix.shape[1]}")
    index = build_index(matrix)
    sanity_check(index, paper_ids)
    time_queries(index)

    out = os.path.join(BASE, args.out)
    faiss.write_index(index, out)
    np.save(os.path.splitext(out)[0] + "_ids.npy", paper_ids)
    print(f"saved index -> {out}")


if __name__ == "__main__":
    main()
