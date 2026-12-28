"""
Shared, batched retrieval evaluation: loading, ranking, the co-citation baseline, and
confidence intervals. Torch and numpy only -- never import faiss here (OpenMP crash on
Apple Silicon).

Everything works on integer paper rows (position in paper_ids.npy) instead of Python lists
of id strings, which keeps the 5M-row histories file in a few hundred MB.
"""

import os
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import scipy.sparse as sp
import torch
import torch.nn.functional as F

MAX_HIST = 5
MISS_RANK = np.iinfo(np.int64).max   # "never retrieved"


@dataclass
class Examples:
    """Row-aligned example arrays. history is (n, MAX_HIST), padded with -1."""
    history: np.ndarray
    positive: np.ndarray
    positive_year: np.ndarray
    length: np.ndarray
    chain: np.ndarray

    def __len__(self) -> int:
        return len(self.positive)

    def take(self, idx: np.ndarray) -> "Examples":
        return Examples(*(getattr(self, f)[idx] for f in self.__dataclass_fields__))


def load_examples(histories_path: str, paper_ids: np.ndarray, split: str) -> Examples:
    """Load one split, in file order, as integer paper rows."""
    cols = ["chain_id", "history_ids", "positive_id", "history_len", "positive_year"]
    t = pq.read_table(histories_path, columns=cols, filters=[("split", "=", split)]).combine_chunks()
    ids = pa.array(np.asarray(paper_ids).astype(str))

    def rows(col) -> np.ndarray:
        return pc.fill_null(pc.index_in(col, ids), -1).to_numpy(zero_copy_only=False).astype(np.int64)

    hist = t["history_ids"].combine_chunks()
    lens = pc.list_value_length(hist).to_numpy(zero_copy_only=False).astype(np.int64)
    flat = rows(hist.flatten())
    start = np.r_[0, np.cumsum(lens)[:-1]]
    history = np.full((len(lens), MAX_HIST), -1, dtype=np.int64)
    for j in range(MAX_HIST):
        has = lens > j
        history[has, j] = flat[start[has] + j]
    # keep known papers contiguous on the left, as the encoder's mask expects
    order = np.argsort(history < 0, axis=1, kind="stable")
    history = np.take_along_axis(history, order, axis=1)
    return Examples(
        history=history,
        positive=rows(t["positive_id"].combine_chunks()),
        positive_year=pc.fill_null(t["positive_year"], 9999).to_numpy().astype(np.int64),
        length=(history >= 0).sum(axis=1),
        chain=t["chain_id"].combine_chunks().dictionary_encode().indices.to_numpy(zero_copy_only=False),
    )


def sample_examples(ex: Examples, n: int | None, seed: int = 42) -> Examples:
    """Same draw as DataFrame.sample(n, random_state=seed), so n=2000 is the original 2,000 users."""
    keep = np.arange(len(ex))
    if n and n < len(ex):
        keep = np.random.RandomState(seed).choice(len(ex), size=n, replace=False)
    ex = ex.take(keep)
    return ex.take(ex.length > 0)


def load_matrix(path: str) -> torch.Tensor:
    """Paper vectors on the unit sphere, where dot product, cosine and L2 all rank the same."""
    return F.normalize(torch.from_numpy(np.load(path).astype("float32")), p=2, dim=1)


def history_vectors(ex: Examples, matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    h = torch.from_numpy(ex.history)
    mask = (h >= 0).float()
    return matrix[h.clamp(min=0)] * mask.unsqueeze(-1), mask


def meanpool_queries(ex: Examples, matrix: torch.Tensor) -> torch.Tensor:
    vecs, _ = history_vectors(ex, matrix)
    return F.normalize(vecs.sum(dim=1), p=2, dim=-1)


def tower_queries(ex: Examples, matrix: torch.Tensor, tower: torch.nn.Module) -> torch.Tensor:
    vecs, mask = history_vectors(ex, matrix)
    with torch.no_grad():
        return torch.cat([tower(v, m)[0] for v, m in zip(vecs.split(4096), mask.split(4096))])


def dense_ranks(queries: torch.Tensor, matrix: torch.Tensor, ex: Examples, batch: int = 512) -> np.ndarray:
    """0-based rank of the held-out paper among all papers, with the user's history removed."""
    hist, pos = torch.from_numpy(ex.history), torch.from_numpy(ex.positive)
    out = []
    for s in range(0, len(queries), batch):
        scores = queries[s:s + batch] @ matrix.T
        r, c = torch.where(hist[s:s + batch] >= 0)
        scores[r, hist[s:s + batch][r, c]] = -float("inf")
        p = pos[s:s + batch]
        target = scores.gather(1, p.clamp(min=0).unsqueeze(1))
        rank = (scores > target).sum(dim=1)
        rank[p < 0] = MISS_RANK
        out.append(rank)
    return torch.cat(out).numpy()


def popularity_ranks(citations: np.ndarray, ex: Examples) -> np.ndarray:
    """Most-cited papers for everyone, minus the user's own history."""
    order = np.argsort(-citations, kind="stable")
    place = np.empty(len(order), dtype=np.int64)
    place[order] = np.arange(len(order))
    target = place[ex.positive]
    ahead = np.where(ex.history >= 0, place[ex.history] < target[:, None], False).sum(axis=1)
    return np.where(ex.positive >= 0, target - ahead, MISS_RANK)


def cocitation_matrix(train: Examples, n_papers: int, max_year: int | None = None) -> sp.csr_matrix:
    """
    Item-item counts: how often two papers shared a TRAINING example, one in the history and
    one as the target. max_year drops training targets published after that year, because
    some training chains contain papers newer than the training cutoff.
    """
    ok = train.positive >= 0
    if max_year is not None:
        ok &= train.positive_year <= max_year
    h, p = train.history[ok], train.positive[ok]
    r, c = np.where(h >= 0)
    a = sp.csr_matrix((np.ones(len(r), dtype=np.float32), (h[r, c], p[r])), shape=(n_papers, n_papers))
    a = (a + a.T).tocsr()
    a.sort_indices()
    return a


def cocitation_ranks(counts: sp.csr_matrix, ex: Examples) -> np.ndarray:
    """Rank papers by summed co-occurrence with the history. Never co-cited -> never retrieved.

    Ties go to the lower row number, so results are deterministic.
    """
    r, c = np.where(ex.history >= 0)
    users = sp.csr_matrix((np.ones(len(r), dtype=np.float32), (r, ex.history[r, c])),
                          shape=(len(ex), counts.shape[0]))
    scores = (users @ counts).tocsr()
    out = np.full(len(ex), MISS_RANK, dtype=np.int64)
    for i in range(len(ex)):
        lo, hi = scores.indptr[i], scores.indptr[i + 1]
        cand, val = scores.indices[lo:hi], scores.data[lo:hi]
        keep = ~np.isin(cand, ex.history[i])
        cand, val = cand[keep], val[keep]
        at = np.where(cand == ex.positive[i])[0]
        if len(at):
            v = val[at[0]]
            out[i] = (val > v).sum() + ((val == v) & (cand < ex.positive[i])).sum()
    return out


def recall(ranks: np.ndarray, k: int = 10) -> np.ndarray:
    return (ranks < k).astype(float)


def ndcg(ranks: np.ndarray, k: int = 10) -> np.ndarray:
    return np.where(ranks < k, 1.0 / np.log2(np.minimum(ranks, k) + 2.0), 0.0)


def cluster_ci(values: np.ndarray, chain: np.ndarray, n_boot: int = 2000, seed: int = 0
               ) -> tuple[float, float]:
    """
    95% bootstrap interval for the mean, resampling whole citation chains.

    Test examples are overlapping windows, so rows from one chain are not independent.
    Pass a per-user difference (model - baseline) to get a paired interval on the gap.
    """
    _, inv = np.unique(chain, return_inverse=True)
    total, size = np.bincount(inv, weights=values), np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, len(size), len(size)), minlength=len(size))
        means[b] = (w @ total) / (w @ size)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)
