"""Score the completed Qwen v3b worker."""

from .relaunch_score import run

if __name__ == "__main__":
    run(cloud=False)
