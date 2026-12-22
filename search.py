"""Type a thought, get the closest quotes and book passages from each search method.

  search.py "I feel lonely even around people"
  search.py --method embed -k 5 "..."

Build the index first with index.py.
"""
import argparse
import pathlib
import re

import numpy as np
import onnxruntime
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parent
INDEX = ROOT / "data/index"
MODEL = pathlib.Path.home() / ".cache/chroma/onnx_models/all-MiniLM-L6-v2/onnx"


# Words too common to say what a thought is about. Ignored in BM25 queries, or "I'm" outweighs "lonely".
FILLER = set("""a an the and or but if so as of at by for from in into on onto to with about than then there here
    i me my mine myself we us our you your he him his she her it its they them their who which what that this these those
    am is are was were be been being do does did have has had will would can could should may might must
    i'm i've i'd i'll we're we've you're you've he's she's it's they're that's there's what's
    don't doesn't didn't isn't aren't wasn't can't couldn't won't wouldn't haven't hasn't hadn't
    not no when while even just only very too also how why where all any some such more most""".split())


def words(text):
    return re.findall(r"[^\W_]+(?:'[^\W_]+)*", text.lower().replace("’", "'"))


class BM25:
    """Keyword search. A row scores for each query word it contains:

        idf(word) * tf * (K1 + 1) / (tf + K1 * (1 - B + B * row_length / average_length))

    idf: rare words count more. tf: repeats count, but less each time (K1 sets how fast that levels off).
    B: long rows are marked down, because they contain more words by chance.

    The index is "inverted": word -> the rows containing it. A query only touches the rows
    that share a word with it, and never looks at the rest.
    """
    K1, B = 1.5, 0.75

    def __init__(self, folder=INDEX):
        saved = np.load(folder / "bm25.npz")
        self.starts, self.rows, self.counts, self.lengths = (saved[k] for k in ("starts", "rows", "counts", "lengths"))
        self.vocab = {w: i for i, w in enumerate((folder / "vocab.txt").read_text().split("\n"))}
        self.norm = self.K1 * (1 - self.B + self.B * self.lengths / self.lengths.mean())

    def scores(self, query):
        total = np.zeros(len(self.lengths), np.float32)
        for word in set(words(query)) - FILLER:
            if (w := self.vocab.get(word)) is None:
                continue
            where = slice(self.starts[w], self.starts[w + 1])
            rows, tf = self.rows[where], self.counts[where].astype(np.float32)
            idf = np.log(1 + (len(total) - len(rows) + 0.5) / (len(rows) + 0.5))
            total[rows] += idf * tf * (self.K1 + 1) / (tf + self.norm[rows])
        return total


class Embedder:
    """MiniLM: text -> 384 numbers with length 1, placed so that similar meanings point the same way."""

    def __init__(self):
        self.tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
        self.tokenizer.enable_truncation(256)  # the file says 128; the model was made for 256
        self.tokenizer.enable_padding()  # pad to the longest text in the batch, not to a fixed length
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 4  # the M2's four fast cores
        self.session = onnxruntime.InferenceSession(str(MODEL / "model.onnx"), options, providers=["CPUExecutionProvider"])

    def __call__(self, texts):
        encoded = self.tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in encoded], np.int64)
        mask = np.array([e.attention_mask for e in encoded], np.int64)
        tokens = self.session.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)})[0]
        vectors = (tokens * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)  # average the word vectors
        return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)


class Embeddings:
    """Meaning search by exact nearest neighbor: compare the thought with every row and keep the closest.

    All vectors have length 1, so the dot product is the cosine of the angle: 1 = same direction, 0 = unrelated.
    """

    def __init__(self, folder=INDEX):
        self.vectors = np.load(folder / "embeddings.npy", mmap_mode="r")
        self.embed = Embedder()

    def scores(self, query):
        return self.vectors @ self.embed([query])[0]


METHODS = {"bm25": BM25, "embed": Embeddings}


def top(scores, k):
    best = np.argpartition(-scores, k)[:k]  # the k highest without sorting everything
    return best[np.argsort(-scores[best])]


def load_rows(folder=INDEX):
    return pq.read_table(folder / "rows.parquet")


def describe(row):
    """Who or what the text comes from. Topic pages name the author only in the source line."""
    source = (row["source_line"] or "")[:140]
    if row["kind"] == "summary":
        return f"{row['title']}, {row['section']} (study-guide summary)"
    if row["kind"] == "topic":
        return f"{source or 'author not given'} [Wikiquote page: {row['title']}]"
    return f"{row['title']}{' — ' + source if source else ''}"


def show(row, rank, score):
    print(f"{rank:>2}. [{score:.2f}] {row['text']}\n      {describe(row)}\n      {row['url'] or 'no link'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("thought")
    parser.add_argument("--method", choices=METHODS, help="default: both")
    parser.add_argument("-k", type=int, default=10)
    args = parser.parse_args()
    table = load_rows()
    for name in [args.method] if args.method else METHODS:
        scores = METHODS[name]().scores(args.thought)
        print(f"\n=== {name}")
        for rank, i in enumerate(top(scores, args.k), 1):
            show(table.slice(int(i), 1).to_pylist()[0], rank, scores[i])


if __name__ == "__main__":
    main()
