"""Check both searches against slow, obvious versions of themselves. Needs a built index: python test_search.py"""
import math

import numpy as np

from search import BM25, FILLER, Embeddings, load_rows, top, words

rows = load_rows()
texts = rows["text"].to_pylist()
sample = np.random.default_rng(1).choice(len(texts), 60, replace=False)


def test_bm25_matches_plain_formula():
    engine, docs = BM25(), [words(t) for t in texts]
    average = sum(map(len, docs)) / len(docs)
    query = "nobody understands how lonely I feel, lonely"
    scores = engine.scores(query)
    df = {w: sum(w in d for d in docs) for w in set(words(query)) - FILLER}
    for i in [*sample, *top(scores, 40)]:
        expected = sum(
            math.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) * docs[i].count(w) * 2.5
            / (docs[i].count(w) + 1.5 * (0.25 + 0.75 * len(docs[i]) / average))
            for w, n in df.items())
        assert abs(scores[i] - expected) < 1e-3, (i, scores[i], expected)


def test_embeddings_line_up_with_rows():
    engine = Embeddings()
    assert len(engine.vectors) == len(texts)
    for i in sample:  # computed alone, a text must match what was stored from its padded batch
        assert engine.vectors[i] @ engine.embed([texts[i]])[0] > 0.999
        assert engine.scores(texts[i]).max() < engine.scores(texts[i])[i] + 1e-3  # a row is its own nearest neighbor


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
