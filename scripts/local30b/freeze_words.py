"""Writes src/implied/local30b/words.json.gz: the word weights (TF-IDF) with which the formula's rule finds related markets.

    python scripts/local30b/freeze_words.py E:/priced-in-pc/_p90_tmp/B3/world2.pkl       # the saved world of the dataset build (our own file)

The rule fits them on markets that opened before 1 July 2026 and had a price in kalshi.db. Fitted again on today's open markets they would be other
weights, and so another formula. The vocabulary must have the hash in the dataset's manifest.
"""
import gzip
import hashlib
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from implied.local30b import live as L  # noqa: E402

VOCABULARY = "706261f835b5c10a81a2204f77142f0387f1d9b7d36c5215522fc3cae6197843"  # model_data/outcome-v1/manifest.json, inputs.vocabulary

with open(sys.argv[1], "rb") as f:
    v = pickle.load(f)[3]
if hashlib.sha256(json.dumps(sorted(v.vocabulary_)).encode()).hexdigest() != VOCABULARY:
    raise SystemExit("not the vocabulary of the dataset")
words = sorted(v.vocabulary_, key=v.vocabulary_.get)
L.WORDS.write_bytes(gzip.compress(json.dumps({"vocabulary_sha256": VOCABULARY, "words": words, "idf": [float(x) for x in v.idf_]}).encode(), mtime=0))
a, b = v, L.frozen_words()
probe = [" ".join(words[i::997]) for i in range(50)] + ["Will the Fed cut rates in March 2027?"]
print(len(words), "words;", L.WORDS.stat().st_size, "bytes; largest difference", abs(a.transform(probe) - b.transform(probe)).max())
