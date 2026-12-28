"""
Generate all figures for the Research Paper Recommender writeup / README.

Every number is HARDCODED, copied from the output of the script named beside each
figure. If you rerun one of those scripts and a number changes, change it here too.

PROVENANCE (important — two training runs exist, don't mix them):
  * The EVALUATED model is user_history_encoder_best.pt, produced by the
    NORMALIZED + CHAIN-GUARDED retrain (random in-batch negatives). Verified: best.pt != last.pt, so early
    stopping fired and `best` is an earlier epoch. Its log is TRAINING_LOG below
    (val loss ~0.32 scale; see "On the loss scale" in ABLATION.md).
  * An earlier abandoned run (no chain guard, val ~0.065 scale, 8 epochs, no
    early stop) is NOT the model behind any result here. Ignore it.

Outputs 5 PNGs into figures/:
  1. coldstart_convergence.png  -- THE figure. 4 methods x input levels + popularity floor.
  2. training_curves.png        -- train falls / val RISES: genuine overfitting, early stop.
  3. popularity_bias.png        -- citation-quartile skew, model vs mean-pool vs corpus.
  4. main_eval.png              -- headline benchmark with 95% intervals, 20,000 users.
  5. histlen_gap.png            -- model vs mean-pool R@10 by history length, 95% intervals, 20,000 users.

Style: clean-academic, readable on GitHub. Colours are SEMANTIC and consistent
across every figure: blue = mean-pool (the winner), red = attention tower (the
loser), grey = category / baselines. Learn the code once, read every plot fast.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUT_DIR = "figures"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 200,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

C_MPOOL = "#2166ac"   # mean-pool — the winner
C_TOWER = "#b2182b"   # attention tower — the loser
C_CAT   = "#999999"   # category — the weak signal
C_POP   = "#666666"   # popularity floor / baselines


# =============================================================================
# 1. COLD-START CONVERGENCE  (the centerpiece)
#    10,000 held-out users, history_len=5, >=3 categories, 1 held-out positive.
#    Seed-paper sweeps 1-4 papers; category sweeps 1-3 (diversity-capped).
# =============================================================================
def fig_coldstart():
    lv_p = [1, 2, 3, 4]
    lv_c = [1, 2, 3]

    data = {
        "Recall@10": {
            "seed_mpool": [0.0173, 0.0184, 0.0198, 0.0218],
            "seed_tower": [0.0084, 0.0095, 0.0125, 0.0122],
            "cat_mpool":  [0.0000, 0.0003, 0.0002],
            "cat_tower":  [0.0001, 0.0001, 0.0002],
            "pop_floor":  0.0125,
        },
        "Recall@100": {
            "seed_mpool": [0.0567, 0.0659, 0.0717, 0.0773],
            "seed_tower": [0.0384, 0.0492, 0.0565, 0.0640],
            "cat_mpool":  [0.0008, 0.0015, 0.0014],
            "cat_tower":  [0.0011, 0.0009, 0.0012],
            "pop_floor":  0.0391,
        },
    }

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (metric, d) in zip(axes, data.items()):
        ax.plot(lv_p, d["seed_mpool"], "o-", color=C_MPOOL, lw=2.2, ms=6,
                label="Seed-paper + mean-pool")
        ax.plot(lv_p, d["seed_tower"], "s-", color=C_TOWER, lw=2.2, ms=6,
                label="Seed-paper + attention tower")
        ax.plot(lv_c, d["cat_mpool"], "^--", color=C_CAT, lw=1.6, ms=5,
                label="Category + mean-pool")
        ax.plot(lv_c, d["cat_tower"], "v--", color=C_CAT, lw=1.6, ms=5, alpha=0.6,
                label="Category + attention tower")
        ax.axhline(d["pop_floor"], color=C_POP, ls=":", lw=2,
                   label=f"Popularity floor ({d['pop_floor']:.4f})")
        ax.set_xlabel("Cold-start signal (number of inputs)")
        ax.set_ylabel(metric)
        ax.set_title(f"Cold-start convergence — {metric}")
        ax.set_xticks(lv_p)
        ax.set_ylim(bottom=0)

    axes[0].legend(loc="upper left", fontsize=9)
    fig.suptitle("Cold-start: precise signal (papers) vs coarse signal (fields)\n"
                 "10,000 held-out users · 5-paper histories · 1 held-out positive",
                 fontsize=12, y=1.06)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/coldstart_convergence.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote coldstart_convergence.png")


# =============================================================================
# 2. TRAINING CURVES  (the overfit story — REAL divergence)
#    Chain-guarded retrain. Train falls, val RISES. Best val = epoch 1.
#    Early stopping fires at epoch 4 (patience=3 exhausted after epoch 1).
#    Verified independently: best.pt != last.pt, so early stop did trigger.
# =============================================================================
def fig_training_curves():
    epochs = [1, 2, 3, 4]
    train  = [0.04975068615469615, 0.04582982505340049,
              0.044847754225224405, 0.044430208477908455]
    val    = [0.3142716463130948,  0.3205049301438644,
              0.32118169692034687, 0.3213635507073543]
    best_epoch = 1   # lowest val loss — the checkpoint that was evaluated

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

    # left: both curves on separate y-axes (very different scales)
    ax1.plot(epochs, train, "o-", color=C_MPOOL, lw=2.2, ms=7, label="Train loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Train loss", color=C_MPOOL)
    ax1.tick_params(axis="y", labelcolor=C_MPOOL)
    ax1.set_xticks(epochs)

    ax1b = ax1.twinx()
    ax1b.plot(epochs, val, "s-", color=C_TOWER, lw=2.2, ms=7, label="Validation loss")
    ax1b.set_ylabel("Validation loss", color=C_TOWER)
    ax1b.tick_params(axis="y", labelcolor=C_TOWER)
    ax1b.spines["top"].set_visible(False)
    ax1b.grid(False)

    ax1.axvline(best_epoch, color="#444444", ls="--", lw=1.3, alpha=0.7)
    ax1.text(best_epoch + 0.08, min(train),
             f"best val (epoch {best_epoch})\n← checkpoint evaluated",
             fontsize=8.5, va="bottom", color="#444444")
    ax1.set_title("Train loss falls while validation loss rises")
    ax1.legend(handles=[
        plt.Line2D([], [], color=C_MPOOL, marker="o", lw=2.2, label="Train loss"),
        plt.Line2D([], [], color=C_TOWER, marker="s", lw=2.2, label="Validation loss"),
    ], loc="center right", fontsize=9)

    # right: normalized to epoch 1 — makes the DIVERGENCE unmistakable
    tr_n = [t / train[0] for t in train]
    va_n = [v / val[0] for v in val]
    ax2.plot(epochs, tr_n, "o-", color=C_MPOOL, lw=2.2, ms=7, label="Train loss")
    ax2.plot(epochs, va_n, "s-", color=C_TOWER, lw=2.2, ms=7, label="Validation loss")
    ax2.axhline(1.0, color="#888888", ls=":", lw=1.2)
    ax2.fill_between(epochs, tr_n, va_n, color="#cccccc", alpha=0.35,
                     label="Generalization gap")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss relative to epoch 1")
    ax2.set_title("Divergence: −10.7% train vs +2.3% validation")
    ax2.set_xticks(epochs)
    ax2.legend(loc="center right", fontsize=9)

    fig.suptitle("Overfitting, as designed — the correlated sliding-window data "
                 "produced genuine train/val divergence\n"
                 "Chain-guarded retrain · early stopping fired at epoch 4 "
                 "(patience=3) · epoch-1 checkpoint used for Experiments 1 to 6",
                 fontsize=11.5, y=1.04)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/training_curves.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote training_curves.png")


# =============================================================================
# 3. POPULARITY BIAS  (citation-quartile skew)
#    All four quartiles measured by rerunning popularity_bias.py against the
#    shipped checkpoint (2,000 test users, quartile edges 8 / 35 / 105).
# =============================================================================
def fig_popularity_bias():
    quartiles = ["Q1\n(lowest cited)", "Q2", "Q3", "Q4\n(most cited)"]
    model    = [14.3, 23.7, 27.2, 34.8]
    meanpool = [17.7, 23.3, 26.7, 32.4]
    corpus   = [25.0, 25.6, 24.5, 24.9]   # ~flat baseline

    x = np.arange(len(quartiles))
    w = 0.26

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.bar(x - w, corpus,   w, label="Corpus baseline (flat)", color="#cccccc",
           edgecolor="white")
    ax.bar(x,     meanpool, w, label="Mean-pool", color=C_MPOOL, edgecolor="white")
    ax.bar(x + w, model,    w, label="Model (attention)", color=C_TOWER,
           edgecolor="white")
    ax.axhline(25, color="#444444", ls="--", lw=1.2, alpha=0.7)
    ax.text(3.42, 25.7, "unbiased (25%)", fontsize=8.5, color="#444444")

    ax.set_xticks(x)
    ax.set_xticklabels(quartiles)
    ax.set_ylabel("% of top-10 recommendations")
    ax.set_title("Popularity bias: both recommenders over-surface highly-cited papers\n"
                 "(bias originates in embedding geometry, not architecture)")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_ylim(0, 42)

    fig.text(0.5, -0.06,
             "All quartiles measured (popularity_bias.py, shipped checkpoint). "
             "Citation quartile edges: 8 / 35 / 105. 2,000 test users.",
             ha="center", fontsize=8, color="#666666")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/popularity_bias.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote popularity_bias.png")


# =============================================================================
# 4. MAIN EVAL  (the headline benchmark)
#    evaluate.py and evaluate.py --cotrained, 20,000 test users (5,961 chains).
# =============================================================================
def fig_main_eval():
    rows = [  # label, Recall@10, 95% interval, colour
        ("Co-citation counts",          0.0896, 0.0847, 0.0942, "#444444"),
        ("Mean-pool, co-trained",       0.0432, 0.0399, 0.0462, C_MPOOL),
        ("Attention, co-trained",       0.0310, 0.0283, 0.0336, C_TOWER),
        ("Mean-pool, original",         0.0213, 0.0192, 0.0234, C_MPOOL),
        ("Attention, original",         0.0134, 0.0117, 0.0151, C_TOWER),
        ("Popularity",                  0.0075, 0.0062, 0.0088, C_CAT),
    ]
    y = np.arange(len(rows))[::-1]
    recall = np.array([r[1] for r in rows])
    err = np.array([[r[1] - r[2] for r in rows], [r[3] - r[1] for r in rows]])

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.barh(y, recall, height=0.62, color=[r[4] for r in rows],
            xerr=err, error_kw={"ecolor": "#222222", "elinewidth": 1.2, "capsize": 3})
    for yi, r in zip(y, rows):
        ax.text(r[3] + 0.0012, yi, f"{r[1]:.4f}", va="center", fontsize=9.5)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("Recall@10 (bars: 95% intervals over citation chains)")
    ax.set_xlim(0, 0.105)
    ax.grid(axis="y", visible=False)
    ax.set_title("Averaging beats attention in both embedding spaces,\n"
                 "and co-citation counts beat both", loc="left")
    fig.text(0.01, -0.03, "Offline evaluation, 20,000 test users, 253,703 papers ranked. "
             "Source: scripts/eval/evaluate.py", fontsize=8, color="#666666")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/main_eval.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote main_eval.png")


# =============================================================================
# 5. HISTORY-LENGTH GAP  (Experiment 5, corrected)
#    eval_by_histlen.py, 20,000 test users. The change in the gap from length 3 to 5
#    is +0.0001 [-0.0057, +0.0056]. An earlier 4,000-user run looked like widening.
# =============================================================================
def fig_histlen_gap():
    lengths = [3, 4, 5]
    series = [  # label, colour, offset, [(gap, low, high) per length]
        ("Original embeddings", "#666666", -0.05,
         [(-0.0086, -0.0127, -0.0049), (-0.0066, -0.0110, -0.0024), (-0.0085, -0.0127, -0.0041)]),
        ("Co-trained embeddings", C_TOWER, 0.05,
         [(-0.0086, -0.0138, -0.0033), (-0.0144, -0.0198, -0.0092), (-0.0141, -0.0200, -0.0081)]),
    ]

    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.axhline(0, color="#444444", lw=1.2)
    ax.text(5.28, 0.0004, "no gap", fontsize=9, color="#444444", ha="right")
    for label, colour, dx, points in series:
        gap, low, high = (np.array(v) for v in zip(*points))
        ax.errorbar(np.array(lengths) + dx, gap, yerr=[gap - low, high - gap], fmt="o",
                    color=colour, ms=7, capsize=4, lw=1.8, label=label)
    ax.set_xticks(lengths)
    ax.set_xlim(2.7, 5.3)
    ax.set_ylim(-0.022, 0.003)
    ax.set_xlabel("User history length (papers)")
    ax.set_ylabel("Recall@10 gap (attention minus mean-pool)")
    ax.set_title("Attention trails averaging at every length,\n"
                 "with no clear trend as histories grow", loc="left")
    ax.legend(loc="lower left", fontsize=9)
    fig.text(0.01, -0.05, "Source: eval_by_histlen.py, 20,000 test users, 95% intervals. Change from length 3 to 5:\n"
             "original +0.0001 [-0.0057, +0.0056], co-trained -0.0055 [-0.0133, +0.0024].",
             fontsize=8, color="#666666")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/histlen_gap.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote histlen_gap.png")


if __name__ == "__main__":
    fig_coldstart()
    fig_training_curves()
    fig_popularity_bias()
    fig_main_eval()
    fig_histlen_gap()
    print(f"\nall figures -> ./{OUT_DIR}/")
