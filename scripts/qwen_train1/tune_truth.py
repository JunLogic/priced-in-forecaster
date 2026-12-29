"""Superseded (review_qwen items 1, 2, 5, 9): the TUNE eval is now three train.py subcommands backed by
implied.distill.tunetruth, so no TUNE report exists without the input freeze and the D-74 sensitivity:
    train.py freeze-tune ...   (before any truth)
    train.py tune-truth ...
    train.py evaluate ...
Never run."""
import sys

if __name__ == "__main__":
    sys.exit("superseded: use scripts/distill/train.py freeze-tune / tune-truth / evaluate")
