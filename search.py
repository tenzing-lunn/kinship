"""Type a thought, get the closest quotes and book passages.

  search.py                     # stays open: type one thought after another, q to stop
  search.py "I feel lonely even around people"
  search.py "Why should I learn to paint" --claim "Learning to paint is worthwhile"    # word the claim yourself
  search.py --method embed -k 5 "..."     # one plain method, without re-sorting

"Against you" sends the thought and up to 10 Wikiquote quotes to Claude. Everything else runs on this machine.
Build the index first with index.py.
"""
import argparse
import json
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
HUB = pathlib.Path.home() / ".cache/huggingface/hub"
RESORT_MODEL = HUB / "models--mixedbread-ai--mxbai-rerank-base-v1/snapshots"
CLASH_MODEL = HUB / "models--MoritzLaurer--DeBERTa-v3-base-mnli-fever-anli/snapshots"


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


class PairReader:
    """A model that reads two texts together and scores the pair (a "cross-encoder").

    Embeddings turn each quote into numbers before the thought exists. This compares them word against word,
    which is far too slow for every row but takes about a second for 100.
    """

    def __init__(self, model):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, logging
        logging.disable_progress_bar()
        folder = next(model.glob("*"))
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(folder, local_files_only=True, dtype=torch.float16)
        self.model = self.model.to("mps").eval()

    def read(self, firsts, seconds, cut, batch=25):
        """One row of raw scores per pair. cut: which side to shorten when a pair is too long."""
        out = [None] * len(firsts)
        order = np.argsort([len(a) + len(b) for a, b in zip(firsts, seconds)])  # similar lengths together, less padding
        for start in range(0, len(order), batch):
            rows = order[start:start + batch]
            pairs = self.tokenizer([firsts[i] for i in rows], [seconds[i] for i in rows], padding=True,
                                   truncation=cut, max_length=320, return_tensors="pt").to("mps")
            with self.torch.inference_mode():
                for i, scores in zip(rows, self.model(**pairs).logits.float().cpu().numpy()):
                    out[i] = scores
        return np.array(out)


class Resorter(PairReader):
    """How well does this quote match this thought?"""

    def __init__(self):
        super().__init__(RESORT_MODEL)

    def scores(self, thought, texts):
        return self.read([thought] * len(texts), texts, "only_second")[:, 0]


class Checker(PairReader):
    """If this quote is true, is the claim true, false, or neither? Returns the chance of "false" for each quote."""

    def __init__(self):
        super().__init__(CLASH_MODEL)

    def clash(self, claim, texts):
        scores = np.exp(self.read(texts, [claim] * len(texts), "only_first"))  # columns: agree, neither, clash
        return scores[:, 2] / scores.sum(1)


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


def show(row, rank, score=None):
    print(f"{rank:>2}. {'' if score is None else f'[{score:.2f}] '}{row['text']}\n      {describe(row)}\n      {row['url'] or 'no link'}")


class Resorted:
    """The default search: the 100 closest by meaning, re-sorted by a model that reads each one next to the thought."""

    def __init__(self):
        with ThreadPoolExecutor() as pool:  # loading the model and reading the index take seconds each, so overlap them
            models = pool.submit(lambda: (Resorter(), Checker()))
            self.table, self.embed = load_rows(), Embedder()
            vectors = np.load(INDEX / "embeddings.npy", mmap_mode="r")
            half = np.empty(vectors.shape, np.float16)  # half the memory, so macOS doesn't keep dropping it
            for start in range(0, len(vectors), 50000):
                half[start:start + 50000] = vectors[start:start + 50000]
        self.resorter, self.checker = models.result()
        self.torch = self.resorter.torch
        self.vectors = self.torch.from_numpy(half).to("mps")

    def closest(self, thought, k=100):
        query = self.torch.from_numpy(self.embed([thought])[0]).half().to("mps")
        return (self.vectors @ query).float().topk(k).indices.cpu().numpy()

    def search(self, thought, k):
        rows = self.table.take(self.closest(thought)).to_pylist()
        scores = self.resorter.scores(thought, [r["text"] for r in rows])
        return [(rows[i], scores[i]) for i in top(scores, k)]

    def against(self, claim, k=10):
        """The k likeliest quotes to argue with the claim. Similar is not the same as agreeing, so first drop
        everything that doesn't clash, then ask the re-sorter which of the rest sound most like an answer.
        Right about half the time at number 1, but usually somewhere in the 10: the Judge picks."""
        rows = self.table.take(self.closest(claim, 300)).to_pylist()
        rows = [r for r in rows if r["kind"] != "summary"]  # BookSum text is personal use only: never send it out
        clash = self.checker.clash(claim, [r["text"] for r in rows])
        rows = [r for r, c in zip(rows, clash) if c > 0.5]
        if not rows:
            return []
        scores = self.resorter.scores(f'Someone who disagrees with this: "{claim}"', [r["text"] for r in rows])
        return [rows[i] for i in np.argsort(-scores)[:k]]


class Judge:
    """Claude, for the two steps the small local models got wrong: wording the claim and picking the quote."""

    def __init__(self):
        import anthropic
        self.client = anthropic.Anthropic()  # finds the key or sign-in by itself

    def ask(self, prompt, name, kind):
        """One question, one answer of the given type (None if Claude gave no usable answer)."""
        reply = self.client.beta.messages.create(
            model="claude-opus-5-6", max_tokens=4000,
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",  # another Claude model steps in on a refusal
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": {
                "type": "object", "properties": {name: {"type": kind}}, "required": [name], "additionalProperties": False}}},
            messages=[{"role": "user", "content": prompt}])
        if reply.stop_reason != "end_turn":
            return None
        return json.loads(next(b.text for b in reply.content if b.type == "text"))[name]

    def claim(self, thought):
        return self.ask(f"""Someone typed this thought into a quote search: <thought>{thought}</thought>

Write the belief behind it as one short, plain claim that another person could disagree with. Keep their side: \
"Why should I learn to paint" becomes "Learning to paint is worthwhile", not the opposite. "I want to be famous" becomes \
"Being famous makes life better". If the thought is only a topic, with no belief behind it, answer with an empty string.""",
                        "claim", "string")

    def pick(self, claim, texts):
        """The index of the quote that really argues with the claim, or None."""
        quotes = "\n".join(f'<quote number="{i}">{t}</quote>' for i, t in enumerate(texts, 1))
        number = self.ask(f"""Someone believes this: <claim>{claim}</claim>

{quotes}

Which quote would they feel is arguing against them? The speaker has to disagree with this claim, not with a \
different one on the same topic, and not merely sound negative. If several do, pick the one most worth thinking about. \
If none does, answer 0: showing nothing is better than showing a quote that agrees or misses the point.""",
                          "number", "integer")
        return number - 1 if number and 1 <= number <= len(texts) else None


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
    parser.add_argument("--claim", help="the thought as a plain claim, to find someone who disagrees with it")
    parser.add_argument("--method", choices=METHODS, help="one plain search, without re-sorting")
    parser.add_argument("-k", type=int, default=3, help="how many quotes to show")
    args = parser.parse_args()
    if not args.thought:
        print("Loading, about 10 seconds...", flush=True)
    if args.method:
        engine = Plain(args.method)
    else:
        import anthropic
        engine, judge = Resorted(), Judge()

    def answer(thought, claim=None):
        if args.method:
            for rank, (row, score) in enumerate(engine.search(thought, args.k), 1):
                show(row, rank, score)
            return
        print("\nWith you")
        for rank, (row, score) in enumerate(engine.search(thought, args.k - 1), 1):
            show(row, rank, score)
        print("\nAgainst you")
        try:
            claim = claim or judge.claim(thought)
            if not claim:
                return print("    There is no claim in this to disagree with.")
            print(f"    if you believe: {claim}")
            rows = engine.against(claim)
            picked = judge.pick(claim, [r["text"] for r in rows]) if rows else None
        except (anthropic.AnthropicError, TypeError) as error:  # the SDK raises TypeError when nobody is signed in
            return print(f"    Could not ask Claude: {error}")
        if picked is None:
            return print("    Nothing close to this disagrees with you.")
        show(rows[picked], args.k)

    if args.thought:
        return answer(args.thought, args.claim)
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
