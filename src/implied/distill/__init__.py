"""Distillation trainer for the clue-only forecaster (Prompt 23, docs/build/DISTILL_PLAN.md).

``data``     row format, split windows, loader guards, context caps, event folds
``targets``  the text answer ("0.37") and the soft label
``losses``   answer-token SFT loss, Bernoulli soft-label loss, value head (needs torch)
``manifest`` run manifest and hashes
``evalhook`` shrink lambda fitted on TRAIN out-of-fold, KL vs B and vs v1.2 on TUNE (pure numpy)
``trainer``  LoRA training loop with resume, prediction (needs torch, peft, transformers)

Only ``trainer`` and ``losses`` import torch; the rest runs in the base environment.
"""
