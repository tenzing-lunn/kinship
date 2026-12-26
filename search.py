"""Type a thought, get the closest quotes and book passages.

  search.py                     # stays open: type one thought after another, q to stop
  search.py "I feel lonely even around people"
  search.py "Why should I learn to paint" --claim "Learning to paint is worthwhile"    # word the claim yourself
  search.py --method embed -k 5 "..."     # one plain method, without re-sorting

Shows one quote with you, one against you and one somewhere else. The search runs on this machine. Claude picks,
so the thought and up to 32 Wikiquote quotes are sent to it.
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


def device(torch):
    """Where the big models run, and how precisely: a Mac's graphics chip, or else the processor, as on a rented server.
    Half-size numbers save memory, but a processor without circuits for them is about 16 times slower with them."""
    return ("mps", torch.float16) if torch.backends.mps.is_available() else ("cpu", torch.float32)


def has_amx():
    """Does this processor have circuits for multiplying half-size numbers? Newer Intel servers do. The models stay full
    size and only the big multiplications are rounded: 2.5 times faster, and the same quotes in every list tested."""
    info = pathlib.Path("/proc/cpuinfo")
    return info.exists() and "amx_bf16" in info.read_text()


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
        self.device, dtype = device(torch)
        self.fast = has_amx()
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(folder, local_files_only=True, dtype=dtype)
        self.model = self.model.to(self.device).eval()

    def read(self, firsts, seconds, cut, batch=25):
        """One row of raw scores per pair. cut: which side to shorten when a pair is too long."""
        out = [None] * len(firsts)
        order = np.argsort([len(a) + len(b) for a, b in zip(firsts, seconds)])  # similar lengths together, less padding
        for start in range(0, len(order), batch):
            rows = order[start:start + batch]
            pairs = self.tokenizer([firsts[i] for i in rows], [seconds[i] for i in rows], padding=True,
                                   truncation=cut, max_length=320, return_tensors="pt").to(self.device)
            with self.torch.inference_mode(), self.torch.autocast("cpu", self.torch.bfloat16, enabled=self.fast):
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
        self.vectors = self.torch.from_numpy(half).to(self.resorter.device)

    def closest(self, thought, k=100):
        query = self.torch.from_numpy(self.embed([thought])[0]).half().to(self.resorter.device)
        return (self.vectors @ query).float().topk(k).indices.cpu().numpy()

    def search(self, thought, k):
        rows = self.table.take(self.closest(thought)).to_pylist()
        rows = [r for r in rows if r["kind"] != "summary"]  # these go to Claude: see against()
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

    def elsewhere(self, directions, k=3):
        """The k best matches for each direction, best first within a direction. No quote twice."""
        found = {}
        for direction in directions:
            rows = [r for r in self.table.take(self.closest(direction, 30)).to_pylist() if r["kind"] != "summary"]
            scores = self.resorter.scores(direction, [r["text"] for r in rows])
            found.update({rows[i]["id"]: rows[i] for i in np.argsort(-scores)[:k]})
        return list(found.values())


class Judge:
    """Claude, for the steps that need judgment: wording the claim, thinking of directions and picking the quotes."""

    def __init__(self):
        import anthropic
        self.client = anthropic.Anthropic()  # finds the key or sign-in by itself

    def ask(self, prompt, name, answer):
        """One question, one answer that fits the given JSON schema (None if Claude gave no usable answer)."""
        reply = self.client.beta.messages.create(
            model="claude-opus-5-6", max_tokens=4000,
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",  # another Claude model steps in on a refusal
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": {
                "type": "object", "properties": {name: answer}, "required": [name], "additionalProperties": False}}},
            messages=[{"role": "user", "content": prompt}])
        if reply.stop_reason != "end_turn":
            return None
        return json.loads(next(b.text for b in reply.content if b.type == "text"))[name]

    def claim(self, thought):
        return self.ask(f"""Someone typed this thought into a quote search: <thought>{thought}</thought>

Write the belief behind it as one short, plain claim that another person could disagree with. Keep their side: \
"Why should I learn to paint" becomes "Learning to paint is worthwhile", not the opposite. "I want to be famous" becomes \
"Being famous makes life better". If the thought is only a topic, with no belief behind it, answer with an empty string.""",
                        "claim", {"type": "string"})

    def directions(self, thought):
        return self.ask(f"""Someone typed this thought into a quote search: <thought>{thought}</thought>

Name 4 directions it could lead that they have probably not considered. Each one starts from their thought and ends \
somewhere they would never have searched for. Do not reword the thought, give the obvious advice, or simply take the \
opposite side. Make the 4 very different from each other. Write each as one short, literal sentence that states the \
idea in everyday words. No images, metaphors or examples: the sentence is used to search a library of quotes, and \
the search would match the image ("hammer", "river") instead of the idea.""",
                        "directions", {"type": "array", "items": {"type": "string"}})

    def pick(self, question, rows):
        """The row that answers the question, or None."""
        quotes = "\n".join(f'<quote number="{i}">{r["text"]}</quote>' for i, r in enumerate(rows, 1))
        number = self.ask(f"{question}\n\n{quotes}\n\nAnswer with the number of the quote, or 0 if none fits.",
                          "number", {"type": "integer"})
        return rows[number - 1] if number and 1 <= number <= len(rows) else None

    def ally(self, thought, rows):
        return self.pick(f"""Someone typed this thought into a quote search: <thought>{thought}</thought>

Which quote below would make them feel "someone else has thought exactly this"? The speaker has to be in the same \
place: sharing the belief, wanting the same thing, or asking (or answering) the same question. It must fit the \
specific point of the thought, not only its topic, and must not mock it or argue with it. If several fit, pick the \
one that says it best. If none does, answer 0: showing nothing is better than a quote that is only on the same topic.""", rows)

    def opponent(self, claim, rows):
        return self.pick(f"""Someone believes this: <claim>{claim}</claim>

Which quote would they feel is arguing against them? The speaker has to disagree with this claim, not with a \
different one on the same topic, and not merely sound negative. If several do, pick the one most worth thinking about. \
If none does, answer 0: showing nothing is better than showing a quote that agrees or misses the point.""", rows)

    def leap(self, thought, rows):
        return self.pick(f"""Someone typed this thought into a quote search: <thought>{thought}</thought>

Which quote below would make them say "I never thought of it that way"? They should see the link to their thought \
without having it explained, and end up somewhere new. Not one that says their thought back to them, gives the \
obvious advice, or merely disagrees. If none does, answer 0: showing nothing is better than a random quote.""", rows)

    def untouched(self, thoughts):
        return self.ask(f"""Someone typed these thoughts into a quote search, over time: <thoughts>{thoughts}</thoughts>

Name 4 directions that none of these thoughts touch and that would still matter to this person. Look at what they keep \
circling, then at what is missing from it. Do not reword a thought, give the obvious advice, or simply take the \
opposite side. Make the 4 very different from each other. Write each as one short, literal sentence that states the \
idea in everyday words. No images, metaphors or examples: the sentence is used to search a library of quotes, and \
the search would match the image ("hammer", "river") instead of the idea.""",
                        "directions", {"type": "array", "items": {"type": "string"}})

    def opening(self, thoughts, rows):
        return self.pick(f"""Someone typed these thoughts into a quote search, over time: <thoughts>{thoughts}</thoughts>

Which quote below would open something new for this person? It has to be about something none of the thoughts are \
about, and still give this person something to think about. Not one that says a thought back to them, gives the obvious \
advice, or merely disagrees. If none does, answer 0: showing nothing is better than a random quote.""", rows)


def three(engine, judge, pool, thought, close, claim=None, shown=None):
    """The three quotes, each as soon as it is found: (job, row or None, the claim it argues with, the rows Claude
    chose from, the directions those rows came from).
    close: the closest rows to the thought. Questions that need no search first are asked while the others run.
    shown: ids that can't be used again. The caller may add to it between quotes."""
    ally = pool.submit(judge.ally, thought, close)
    directions = pool.submit(judge.directions, thought)
    claimed = pool.submit(lambda: claim or judge.claim(thought))
    shown = set() if shown is None else shown  # one quote never gets two jobs

    def pick(job, choose, about, rows):
        rows = [r for r in rows if r["id"] not in shown]
        row = choose(about, rows) if rows else None
        shown.update([row["id"]] if row else [])
        return job, row, rows

    ally = ally.result()
    shown.update([ally["id"]] if ally else [])
    yield "with", ally, None, close, None
    claim = claimed.result()
    job, row, rows = pick("against", judge.opponent, claim, engine.against(claim) if claim else [])
    yield job, row, claim, rows, None
    directions = directions.result() or []
    job, row, rows = pick("elsewhere", judge.leap, thought, engine.elsewhere(directions))
    yield job, row, None, rows, directions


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
    parser.add_argument("-k", type=int, default=3, help="how many quotes to show with --method")
    args = parser.parse_args()
    if not args.thought:
        print("Loading, about 10 seconds...", flush=True)
    if args.method:
        engine = Plain(args.method)
    else:
        import anthropic
        engine, judge, pool = Resorted(), Judge(), ThreadPoolExecutor()

    def ask_claude(thought, claim, close):
        empty = {"with": "Nothing close to this thinks the same.", "against": "Nothing close to this disagrees with you.",
                 "elsewhere": "Found nowhere worth sending you."}
        titles = {"with": "With you", "against": "Against you", "elsewhere": "Somewhere else"}
        for rank, (job, row, believed, *_) in enumerate(three(engine, judge, pool, thought, close, claim), 1):
            print(f"\n{titles[job]}")
            if believed:
                print(f"    if you believe: {believed}")
            if row:
                show(row, rank)
            elif job == "against" and not believed:
                print("    There is no claim in this to disagree with.")
            else:
                print(f"    {empty[job]}")

    def answer(thought, claim=None):
        if args.method:
            for rank, (row, score) in enumerate(engine.search(thought, args.k), 1):
                show(row, rank, score)
            return
        close = engine.search(thought, 10)
        try:
            ask_claude(thought, claim, [r for r, _ in close])
        except (anthropic.AnthropicError, TypeError) as error:  # the SDK raises TypeError when nobody is signed in
            print(f"\nCould not ask Claude: {error}\nThe closest quote without it:")
            show(close[0][0], 1)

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
