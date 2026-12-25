"""Type a thought, get the closest quotes and book passages.

  search.py                     # stays open: type one thought after another, q to stop
  search.py "I feel lonely even around people"
  search.py --method embed -k 5 "..."     # one plain method, without re-sorting

Build the index first with index.py.
"""
import argparse
import pathlib
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import onnxruntime
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parent
INDEX = ROOT / "data/index"
MODEL = pathlib.Path.home() / ".cache/chroma/onnx_models/all-MiniLM-L6-v2/onnx"
RESORT_MODEL = pathlib.Path.home() / ".cache/huggingface/hub/models--mixedbread-ai--mxbai-rerank-base-v1/snapshots"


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


class Resorter:
    """Reads the thought and one quote together and scores the pair (a "cross-encoder").

    Embeddings turn each quote into numbers before the thought exists. This compares them word against word,
    which is far too slow for every row but takes about a second for 100.
    """

    def __init__(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, logging
        logging.disable_progress_bar()
        folder = next(RESORT_MODEL.glob("*"))
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(folder, local_files_only=True, dtype=torch.float16)
        self.model = self.model.to("mps").eval()

    def scores(self, thought, texts, batch=25):
        out = np.zeros(len(texts), np.float32)
        order = np.argsort([len(t) for t in texts])  # similar lengths together, so little padding is wasted
        for start in range(0, len(texts), batch):
            rows = order[start:start + batch]
            pairs = self.tokenizer([thought] * len(rows), [texts[i] for i in rows], padding=True,
                                   truncation="only_second", max_length=320, return_tensors="pt").to("mps")
            with self.torch.inference_mode():
                out[rows] = self.model(**pairs).logits[:, 0].float().cpu().numpy()
        return out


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


class Resorted:
    """The default search: the 100 closest by meaning, re-sorted by a model that reads each one next to the thought."""

    def __init__(self):
        with ThreadPoolExecutor() as pool:  # loading the model and reading the index take seconds each, so overlap them
            resorter = pool.submit(Resorter)
            self.table, self.embed = load_rows(), Embedder()
            vectors = np.load(INDEX / "embeddings.npy", mmap_mode="r")
            half = np.empty(vectors.shape, np.float16)  # half the memory, so macOS doesn't keep dropping it
            for start in range(0, len(vectors), 50000):
                half[start:start + 50000] = vectors[start:start + 50000]
        self.resorter = resorter.result()
        self.torch = self.resorter.torch
        self.vectors = self.torch.from_numpy(half).to("mps")

    def closest(self, thought, k=100):
        query = self.torch.from_numpy(self.embed([thought])[0]).half().to("mps")
        return (self.vectors @ query).float().topk(k).indices.cpu().numpy()

    def search(self, thought, k):
        rows = self.table.take(self.closest(thought)).to_pylist()
        scores = self.resorter.scores(thought, [r["text"] for r in rows])
        return [(rows[i], scores[i]) for i in top(scores, k)]


class Plain:
    """One method on its own, with no re-sorting."""

    def __init__(self, name):
        self.table, self.method = load_rows(), METHODS[name]()

    def search(self, thought, k):
        scores = self.method.scores(thought)
        return [(self.table.slice(int(i), 1).to_pylist()[0], scores[i]) for i in top(scores, k)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("thought", nargs="?", help="leave out to keep typing thoughts")
    parser.add_argument("--method", choices=METHODS, help="one plain search, without re-sorting")
    parser.add_argument("-k", type=int, default=3, help="how many quotes to show")
    args = parser.parse_args()
    if not args.thought:
        print("Loading, about 10 seconds...", flush=True)
    engine = Plain(args.method) if args.method else Resorted()

    def answer(thought):
        for rank, (row, score) in enumerate(engine.search(thought, args.k), 1):
            show(row, rank, score)

    if args.thought:
        return answer(args.thought)
    while True:
        try:
            thought = input("\nYour thought (q to stop): ").strip()
        except (EOFError, KeyboardInterrupt):
            return print()
        if thought.lower() == "q":
            return
        if thought:
            answer(thought)


if __name__ == "__main__":
    main()
