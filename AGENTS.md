# Project: Research Paper Recommender

Two-tower recommender (frozen SciBERT paper tower + self-attention user tower)
over a 253K-paper corpus. The headline result is negative: mean-pool beats the
learned tower. ABLATION.md documents what was ruled out; the cause is not proven. Python + PyTorch.

## Layout
- `scripts/data_collection/` — corpus/citation fetching and cleaning pipeline
- `scripts/models/` — `two_tower.py` (model defs + Kaggle training entrypoint),
  `encoders.py` (the one user-tower definition; import it, never copy it),
  plus the Exp 7–8 trainers `train_paper_projection.py` and `train_cotrained.py`
- `scripts/retrieval/` — embedding-cache export, FAISS index build, FAISS-vs-eval parity check, and the Exp 7–8
  index builders (`build_matrix_from_projection.py`, `build_cotrained_matrix.py`,
  `rebuild_matrix_trainedproj.py`)
- `scripts/eval/` — benchmark and the eight ablation experiments, plus supplementary
  diagnostics (`diag_space_geometry.py`, `diag_build_768_sample.py`,
  `diag_dispersion_eval.py`, `diag_contaminated_hist.py`)
- `scripts/recommend.py` — offline title-based demo (faiss + numpy only)
- `tests/` — fast pytest suite on tiny synthetic data; runs in CI, needs no artifacts
- `scripts/tests/` — data checks that need the real artifacts (run directly with python)
- `docs/DETAILS.md` — architecture, data, engineering notes, script index

## Constraints
- `data/` and `*.pt` are gitignored artifacts. Never commit them; never
  regenerate or overwrite them without being asked — eval results depend on
  the exact shipped versions.
- Never import torch and faiss in the same process (OpenMP crash on Apple
  Silicon). Eval scripts search in plain torch for this reason.
- API keys come from the `S2_API_KEY` env var only. Never hardcode.

- Run `pytest` before committing.
- Every number in the docs comes from a script in this repo, with the test-user count and a
  confidence interval. Say "offline evaluation", never "serving" or "deployed".

## Style
- Prefer explicit over clever. Type hints on new functions.
- Name generated artifacts after the config that produced them
  (e.g. `training_log_hardneg.csv`).
