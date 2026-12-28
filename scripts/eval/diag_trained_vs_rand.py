"""
DIAGNOSTIC 2: did training actually accomplish anything?

Compares the TRAINED encoder against a RANDOM-INIT encoder (same architecture,
untrained weights) on Recall@10. This is the single most diagnostic test you can
run, because it cleanly separates your two hypotheses:

  * trained ~= random  -> training did essentially NOTHING. The problem is the
                          training setup (objective too easy, LR, whatever), not
                          the architecture. Fix training.
  * trained >> random  -> training worked; the model learned something real, and
                          broken training is not why it loses to mean-pool. Look
                          elsewhere (data, features, design).

Also compares both against mean-pool as the reference baseline.

TORCH ONLY. No faiss.
"""

import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO_ROOT   = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from scripts.eval import retrieval as rt  # noqa: E402
from scripts.models.encoders import UserHistoryEncoder  # noqa: E402

BASE        = os.environ.get("RPR_DATA_DIR", os.path.join(REPO_ROOT, "data", "training_data"))
HISTORIES   = os.path.join(BASE, "histories.parquet")
MATRIX_PATH = os.path.join(BASE, "paper_matrix.npy")
IDS_PATH    = os.path.join(BASE, "paper_ids.npy")
CKPT_PATH   = os.path.join(REPO_ROOT, "scripts", "models", "user_history_encoder_best.pt")
EMBED_DIM   = 256
K           = 10
N_EVAL      = 3000


def recall_at_k(ranked, rel, k=10):
    return 1.0 if rel in ranked[:k] else 0.0

def topk(q, matrix_t, paper_ids, k, exclude):
    d = matrix_t @ q   # unit vectors: highest dot product == smallest L2 distance
    d[list(exclude)] = -float('inf')
    idx = torch.topk(d, k).indices.cpu().numpy()
    return [paper_ids[i] for i in idx]


def eval_encoder(model, test, matrix_t, id_to_idx, paper_ids):
    recalls = []
    for _, row in test.iterrows():
        ids = [str(x) for x in row['history_ids'] if str(x) in id_to_idx]
        if not ids:
            continue
        pos = str(row['positive_id'])
        idxs = [id_to_idx[x] for x in ids]
        hv = matrix_t[idxs]
        L = hv.shape[0]
        with torch.no_grad():
            fp, _ = model(hv.unsqueeze(0), torch.ones(1, L))
        r = topk(fp.squeeze(0), matrix_t, paper_ids, K, set(idxs))
        recalls.append(recall_at_k(r, pos, K))
    return np.array(recalls)


def eval_meanpool(test, matrix_t, id_to_idx, paper_ids):
    recalls = []
    for _, row in test.iterrows():
        ids = [str(x) for x in row['history_ids'] if str(x) in id_to_idx]
        if not ids:
            continue
        pos = str(row['positive_id'])
        idxs = [id_to_idx[x] for x in ids]
        mp = F.normalize(matrix_t[idxs].mean(0), p=2, dim=-1)
        r = topk(mp, matrix_t, paper_ids, K, set(idxs))
        recalls.append(recall_at_k(r, pos, K))
    return np.array(recalls)


def main():
    matrix = np.load(MATRIX_PATH).astype('float32')
    paper_ids = [str(p) for p in np.load(IDS_PATH, allow_pickle=True)]
    id_to_idx = {p: i for i, p in enumerate(paper_ids)}
    matrix_t = F.normalize(torch.from_numpy(matrix), p=2, dim=1)

    h = pd.read_parquet(HISTORIES)
    test = h[h['split'] == 'test'].sample(min(N_EVAL, (h['split']=='test').sum()), random_state=42)
    print(f"evaluating on {len(test)} test users\n")

    # trained
    trained = UserHistoryEncoder(EMBED_DIM)
    trained.load_state_dict(torch.load(CKPT_PATH, map_location='cpu'))
    trained.eval()
    r_trained = eval_encoder(trained, test, matrix_t, id_to_idx, paper_ids)

    # random init (same arch, fresh weights) -- average a few seeds for stability
    rand_scores = []
    for seed in [0, 1, 2]:
        torch.manual_seed(seed)
        rnd = UserHistoryEncoder(EMBED_DIM)
        rnd.eval()
        rand_scores.append(eval_encoder(rnd, test, matrix_t, id_to_idx, paper_ids))
    r_random = np.mean(rand_scores, axis=0)   # per user, averaged over the seeds

    r_mp = eval_meanpool(test, matrix_t, id_to_idx, paper_ids)

    chain = test['chain_id'].to_numpy()
    ci = [rt.cluster_ci(r, chain) for r in (r_trained, r_random, r_mp)]
    r_trained, r_random, r_mp = (float(r.mean()) for r in (r_trained, r_random, r_mp))
    print(f"{'encoder':<20} {'Recall@10':>10}   95% CI")
    print("-" * 50)
    print(f"{'trained model':<20} {r_trained:>10.4f}   [{ci[0][0]:.4f}, {ci[0][1]:.4f}]")
    print(f"{'RANDOM-init model':<20} {r_random:>10.4f}   [{ci[1][0]:.4f}, {ci[1][1]:.4f}] (avg of 3 seeds)")
    print(f"{'mean-pool baseline':<20} {r_mp:>10.4f}   [{ci[2][0]:.4f}, {ci[2][1]:.4f}]")

    print("\nVERDICT:")
    lift = r_trained - r_random
    print(f"  trained - random = {lift:+.4f}")
    if lift < 0.002:
        print("  -> training barely moved the needle vs random weights.")
        print("     The TRAINING is the problem, not the architecture. The objective")
        print("     is too easy / uninformative to teach the attention anything useful.")
    else:
        print("  -> training clearly beat random init. The model DID learn something;")
        print("     broken training is not the reason it loses to mean-pool.")
    print(f"\n  Either way, mean-pool ({r_mp:.4f}) is the bar. If neither trained nor")
    print(f"  random beats it, this experiment does not say why.")


if __name__ == "__main__":
    main()