"""Score the completed Haiku 5.5 worker."""

from .relaunch_score import run

if __name__ == "__main__":
    run(cloud=True)
