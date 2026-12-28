"""
Fast tests on small fake data: no downloads, no API key, no real artifacts.

    pip install -r requirements-test.txt && pytest
"""

import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from scripts.data_collection import build_histories as bh  # noqa: E402
from scripts.eval import retrieval as rt  # noqa: E402
from scripts.models import two_tower as tt  # noqa: E402
from scripts.models.encoders import UserHistoryEncoder  # noqa: E402


def examples(history, positive, year=None, chain=None) -> rt.Examples:
    h = np.full((len(history), rt.MAX_HIST), -1, dtype=np.int64)
    for i, row in enumerate(history):
        h[i, :len(row)] = row
    n = len(history)
    return rt.Examples(h, np.array(positive), np.array(year or [2020] * n), (h >= 0).sum(1),
                       np.array(chain if chain is not None else range(n)))


# ---------- the user tower and its training inputs ----------
def test_training_and_eval_share_one_encoder():
    from scripts.eval import evaluate
    assert tt.UserHistoryEncoder is evaluate.UserHistoryEncoder is UserHistoryEncoder


def test_user_vectors_are_unit_norm_even_with_inflated_weights():
    model = UserHistoryEncoder()
    with torch.no_grad():
        model.projection.weight.mul_(10_000)
    x, mask = torch.randn(8, 5, 256), torch.ones(8, 5)
    raw, _ = model.encode_unnormalized(x, mask)
    out, _ = model(x, mask)
    assert raw.norm(dim=1).min() > 100
    assert torch.allclose(out.norm(dim=1), torch.ones(8), atol=1e-5)


def test_padding_does_not_change_the_user_vector():
    model = UserHistoryEncoder().eval()
    x = torch.randn(1, 3, 256)
    padded = torch.cat([x, torch.randn(1, 2, 256)], dim=1)
    a, _ = model(x, torch.ones(1, 3))
    b, _ = model(padded, torch.tensor([[1., 1., 1., 0., 0.]]))
    assert torch.allclose(a, b, atol=1e-5)


def test_training_vectors_are_normalized():
    cache = {p: torch.randn(256) * 4 for p in "abcd"}
    df = pd.DataFrame({"chain_id": ["x"], "history_ids": [["a", "b", "c"]], "positive_id": ["d"]})
    item = tt.CachedTripletDataset(df, cache)[0]
    assert torch.allclose(item["history_embeddings"].norm(dim=1), torch.ones(3), atol=1e-5)
    assert item["positive_embedding"].norm().item() == pytest.approx(1.0, abs=1e-5)


def test_negatives_never_come_from_the_same_chain():
    chain = torch.tensor([0, 0, 0, 1, 1, 2, 3, 3])
    positive = torch.arange(8).float().unsqueeze(1)
    for seed in range(50):
        neg, valid = tt.sample_negatives(positive, chain, torch.Generator().manual_seed(seed))
        picked = neg.squeeze(1).long()
        assert (chain[picked][valid] != chain[valid]).all()


# ---------- building histories ----------
def test_primary_field_survives_a_parquet_round_trip(tmp_path):
    fields = [[{"category": "Computer Science", "source": "s2"}], [{"category": "Medicine", "source": "s2"}]]
    pd.DataFrame({"s2FieldsOfStudy": fields}).to_parquet(tmp_path / "c.parquet")
    col = pd.read_parquet(tmp_path / "c.parquet")["s2FieldsOfStudy"]
    assert isinstance(col.iloc[0], np.ndarray)   # the type the old parser silently rejected
    assert [bh._parse_primary_field(v) for v in col] == ["Computer Science", "Medicine"]


def test_all_null_column_is_refused():
    with pytest.raises(ValueError, match="100% null"):
        bh.check_not_all_null(pa.table({"f": pa.array([None, None], pa.string())}), ["f"])


def test_windows_and_chain_level_split():
    rows = []
    for c in range(10):
        chain = [f"{c}_{i}" for i in range(6)]
        rows += bh.extract_windows(chain, f"c{c}", "reference", 2010 + c, {p: 2000 for p in chain}, {})
    assert {r["history_len"] for r in rows} == {3, 4, 5}
    assert len(rows) == 10 * (3 + 2 + 1)
    bh.assign_splits(rows, 0.8, 0.1)
    df = pd.DataFrame(rows)
    assert (df.groupby("chain_id")["split"].nunique() == 1).all()
    assert df[df.split == "train"].chain_year.max() < df[df.split == "test"].chain_year.min()


# ---------- metrics and baselines ----------
def test_ranks_match_brute_force_and_exclude_history():
    torch.manual_seed(0)
    m = F.normalize(torch.randn(60, 16), dim=1)
    ex = examples([[1, 2, 3], [4, 5, 6, 7]], [10, 20])
    q = rt.meanpool_queries(ex, m)
    for i, r in enumerate(rt.dense_ranks(q, m, ex)):
        order = [j for j in torch.argsort(-(m @ q[i])).tolist() if j not in ex.history[i]]
        assert order.index(ex.positive[i]) == r


def test_recall_and_ndcg():
    ranks = np.array([0, 9, 10, rt.MISS_RANK])
    assert rt.recall(ranks).tolist() == [1, 1, 0, 0]
    assert rt.ndcg(ranks)[0] == 1.0 and rt.ndcg(ranks)[1] == pytest.approx(1 / np.log2(11))
    assert rt.ndcg(ranks)[2:].tolist() == [0, 0]


def test_popularity_skips_the_users_own_papers():
    cites = np.array([100, 90, 80, 70])
    assert rt.popularity_ranks(cites, examples([[0, 1, 3]], [2])).tolist() == [0]


def test_cocitation_counts_and_year_cutoff():
    train = examples([[0, 1, 2], [0, 1, 3], [0, 1, 2]], [5, 5, 6], year=[2020, 2020, 2024])
    test = examples([[0, 1, 4], [0, 1, 4], [7, 8, 9]], [5, 6, 5])
    assert rt.cocitation_ranks(rt.cocitation_matrix(train, 10), test).tolist() == [0, 1, rt.MISS_RANK]
    old_only = rt.cocitation_ranks(rt.cocitation_matrix(train, 10, max_year=2021), test)
    assert old_only.tolist() == [0, rt.MISS_RANK, rt.MISS_RANK]


def test_chain_bootstrap_is_wider_when_rows_repeat():
    v = np.random.default_rng(0).integers(0, 2, 50).astype(float)
    lo, hi = rt.cluster_ci(np.repeat(v, 20), np.repeat(np.arange(50), 20))
    lo2, hi2 = rt.cluster_ci(np.repeat(v, 20), np.arange(1000))
    assert hi - lo > 2 * (hi2 - lo2)


def test_load_examples_keeps_file_order_and_drops_unknown_papers(tmp_path):
    t = pa.table({"chain_id": ["a", "b", "b"], "split": ["test", "train", "test"],
                  "history_ids": [["p0", "nope", "p2"], ["p1"], ["p3", "p1", "p0"]],
                  "positive_id": ["p1", "p2", "p2"], "history_len": [3, 1, 3],
                  "positive_year": [2020, 2020, None]})
    pq.write_table(t, tmp_path / "h.parquet")
    ex = rt.load_examples(str(tmp_path / "h.parquet"), np.array(["p0", "p1", "p2", "p3"]), "test")
    assert ex.history[:, :3].tolist() == [[0, 2, -1], [3, 1, 0]]
    assert ex.positive.tolist() == [1, 2] and ex.length.tolist() == [2, 3]


# ---------- FAISS, in its own process so it never meets torch ----------
FAISS_CHECK = """
import sys, numpy as np
sys.path.insert(0, {root!r})
from scripts.retrieval.build_faiss_index import build_index
from scripts.recommend import recommend
rng = np.random.default_rng(0)
raw = (rng.normal(size=(500, 256)) * rng.uniform(1, 8, (500, 1))).astype("float32")
unit = raw / np.linalg.norm(raw, axis=1, keepdims=True)
q = rng.normal(size=(20, 256)).astype("float32"); q /= np.linalg.norm(q, axis=1, keepdims=True)
index = build_index(raw)
_, got = index.search(q, 10)
assert (got == np.argsort(-(q @ unit.T), axis=1)[:, :10]).all(), "index disagrees with cosine ranking"
recs = [r for r, _ in recommend(index, [1, 2, 3], 10)]
s = unit @ unit[[1, 2, 3]].mean(0); s[[1, 2, 3]] = -9
assert recs == np.argsort(-s)[:10].tolist(), "recommend() disagrees with brute force"
assert "torch" not in sys.modules
print("ok")
"""


def test_faiss_index_matches_cosine_ranking_and_demo():
    out = subprocess.run([sys.executable, "-c", FAISS_CHECK.format(root=REPO_ROOT)], capture_output=True, text=True)
    assert out.stdout.strip() == "ok", out.stderr
