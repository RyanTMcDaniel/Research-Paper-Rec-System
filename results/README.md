# results

`training_log_hardneg.csv` is the per-epoch log of the run that produced
`scripts/models/user_history_encoder_best.pt`: normalized geometry, chain-guarded random
negatives, 4 epochs, early stopping after epoch 1's best validation loss. The file name says
"hardneg" for historical reasons. The negatives were random in-batch papers, not hard ones.

That checkpoint backs the original-model rows in README.md and Experiments 1 to 6 in
ABLATION.md. Experiments 7 and 8 use their own checkpoints, listed in ABLATION.md's Provenance
section.

`legacy/` holds the logs of two earlier runs without the chain guard (8 epochs each, validation
loss around 0.065). They are superseded and produced no checkpoint used here. They are kept only
as the loss-scale comparison in ABLATION.md.
