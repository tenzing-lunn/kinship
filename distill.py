"""Experiment: can the slow re-sorter teach the fast embedding model to find better quotes?

  distill.py label 2000     # the teacher scores practice pairs, about 10 min; stops and resumes safely
  distill.py train          # the student learns to rank them the same way
  distill.py test           # compare on the 50 real thoughts, which are never trained on

Only the thought's side is trained. The 610,000 stored quote vectors stay as they are, so nothing needs re-indexing.
Practice thoughts are short quotes from the library: nobody's real thoughts, and nothing Claude picked.

Pass rule, set 2026-12-25 before any result. Pool the 500 closest by each model, let the teacher score them all, and
call its 10 best "the gold". Recall: how much of the gold is in a model's own 100 closest.
1. The student's average recall is at least 5 points higher, and the 95% interval of the gain is above zero.
2. It also beats the free alternative: no training, but the re-sorter reads 300 quotes instead of 100.
Passing only earns a blind test by a person. The teacher is not the truth: the student could learn to fool it.
"""
import pathlib
import sys
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from search import HUB, INDEX, Resorter, load_rows, words

OUT = pathlib.Path(__file__).resolve().parent / "data/distill"
STUDENT = next((HUB / "models--sentence-transformers--all-MiniLM-L6-v2/snapshots").glob("*"))
CHUNK = 50


def library():
    vectors = np.load(INDEX / "embeddings.npy", mmap_mode="r")
    half = np.empty(vectors.shape, np.float16)
    for start in range(0, len(vectors), 50000):
        half[start:start + 50000] = vectors[start:start + 50000]
    return load_rows(), torch.from_numpy(half).to("mps")


def practice(table, n):
    """Row numbers of n random short quotes to use as thoughts."""
    order = np.random.default_rng(0).permutation(len(table))[:n * 10]
    rows = table.take(order).to_pylist()
    return [int(i) for i, r in zip(order, rows) if r["kind"] != "summary" and 4 <= len(words(r["text"])) <= 14][:n]


def label(n):
    OUT.mkdir(exist_ok=True)
    table, vectors = library()
    texts, teacher, rng = table["text"], Resorter(), np.random.default_rng(1)
    kinds = np.array(table["kind"].to_pylist())
    queries = practice(table, n)
    for part in range(0, len(queries), CHUNK):
        file = OUT / f"labels-{part:05}.npz"
        if file.exists():
            continue
        started, picked, scored = time.time(), [], []
        for q in queries[part:part + CHUNK]:
            thought = texts[q].as_py()
            near = (vectors @ vectors[q]).float().topk(3000).indices.cpu().numpy()
            said = set(words(thought))  # leave out the quote itself and its copies on other pages
            near = [i for i in near if kinds[i] != "summary"]
            # close ones to get the order right, far ones because those are what the fast model misses
            some = np.concatenate([rng.choice(near[a:b], k, replace=False) for a, b, k in [(0, 30, 12), (30, 100, 10), (100, 1000, 12)]])
            some = [int(i) for i in some if len(said & set(words(texts[int(i)].as_py()))) < 0.7 * len(said)]
            some = (some + [-1] * 34)[:34]
            real = [i for i in some if i >= 0]
            scores = np.full(34, np.nan)
            scores[:len(real)] = teacher.scores(thought, [texts[i].as_py() for i in real])
            picked.append(some)
            scored.append(scores)
        np.savez(file, queries=queries[part:part + CHUNK], picked=picked, scores=scored)
        print(f"{part + CHUNK}/{len(queries)}  {time.time() - started:.0f}s", flush=True)


class Student:
    def __init__(self, folder=STUDENT):
        self.tokenizer = AutoTokenizer.from_pretrained(STUDENT, local_files_only=True)
        self.model = AutoModel.from_pretrained(folder, local_files_only=True, dtype=torch.float32).to("mps")

    def __call__(self, texts):
        batch = self.tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to("mps")
        mask = batch["attention_mask"][..., None]
        tokens = self.model(**batch).last_hidden_state
        return torch.nn.functional.normalize((tokens * mask).sum(1) / mask.sum(1), dim=1)


def train(epochs=6, sharp=20.0):
    torch.manual_seed(0)
    files = [np.load(f) for f in sorted(OUT.glob("labels-*.npz"))]
    queries, picked, scores = (np.concatenate([f[k] for f in files]) for k in ("queries", "picked", "scores"))
    texts = load_rows()["text"]
    thoughts = [texts[int(q)].as_py() for q in queries]
    vectors = np.load(INDEX / "embeddings.npy", mmap_mode="r")
    quotes = torch.tensor(np.stack([vectors[np.maximum(p, 0)] for p in picked]))
    gone = torch.tensor(picked < 0)
    goal = torch.tensor(np.nan_to_num(scores), dtype=torch.float32).masked_fill(gone, -1e4).softmax(1)
    student, held = Student(), len(thoughts) // 10  # the last tenth is only for choosing when to stop
    steps = torch.optim.AdamW(student.model.parameters(), lr=2e-5)

    def loss(i):
        ours = (quotes[i].to("mps") @ student([thoughts[j] for j in i])[..., None])[..., 0] * sharp
        ours = ours.masked_fill(gone[i].to("mps"), -1e4).log_softmax(1)
        return torch.nn.functional.kl_div(ours, goal[i].to("mps"), reduction="batchmean")

    def check():
        student.model.eval()
        with torch.inference_mode():
            return np.mean([loss(np.arange(a, min(a + 50, len(thoughts)))).item() for a in range(len(thoughts) - held, len(thoughts), 50)])

    best = check()
    print(f"{len(thoughts) - held} to learn from, {held} held out. Held-out loss before training: {best:.4f}", flush=True)
    for epoch in range(epochs):
        student.model.train()
        order, total = np.random.default_rng(epoch).permutation(len(thoughts) - held), []
        for a in range(0, len(order), 32):
            value = loss(order[a:a + 32])
            steps.zero_grad(), value.backward(), steps.step()
            total.append(value.item())
        now = check()
        print(f"round {epoch + 1}: learning loss {np.mean(total):.4f}, held-out loss {now:.4f}{'  saved' if now < best else ''}", flush=True)
        if now < best:
            best = now
            student.model.save_pretrained(OUT / "student")


def closest(vectors, model, thought, k, allowed):
    with torch.inference_mode():
        q = model([thought])[0].half()
    return [i for i in (vectors @ q).float().topk(k + 100).indices.cpu().tolist() if allowed[i]][:k]


def test():
    root = pathlib.Path(__file__).resolve().parent / "eval"
    thoughts = [t for f in sorted(root.glob("thoughts*.txt")) for t in f.read_text().splitlines() if t.strip()]
    table, vectors = library()
    allowed, texts, teacher = np.array(table["kind"].to_pylist()) != "summary", table["text"], Resorter()
    old, new = Student(), Student(OUT / "student")
    old.model.eval(), new.model.eval()
    recall, tops = [], []
    for t in thoughts:
        a, b = closest(vectors, old, t, 500, allowed), closest(vectors, new, t, 500, allowed)
        pool = list(dict.fromkeys(a + b))
        score = dict(zip(pool, teacher.scores(t, [texts[i].as_py() for i in pool])))
        gold = set(sorted(pool, key=score.get)[-10:])
        lists = {"before": a[:100], "after": b[:100], "read 300": a[:300], "half and half": list(dict.fromkeys(x for p in zip(a, b) for x in p))[:100]}
        recall.append([len(gold & set(l)) / 10 for l in lists.values()])
        first = {k: max(l, key=score.get) for k, l in lists.items()}
        tops.append((t, first["before"], first["after"], score[first["before"]], score[first["after"]]))
    recall = np.array(recall)
    rng = np.random.default_rng(0)
    for k, name in enumerate(lists):
        gain = recall[:, k] - recall[:, 0]
        spread = np.percentile([rng.choice(gain, len(gain)).mean() for _ in range(5000)], [2.5, 97.5])
        print(f"{name:14} recall {recall[:, k].mean():.1%}  gain {gain.mean():+.1%} (95%: {spread[0]:+.1%} to {spread[1]:+.1%})"
              f"  better on {(gain > 0).sum()}, worse on {(gain < 0).sum()} of {len(gain)}")
    print(f"\nTop quote changed on {sum(a != b for _, a, b, *_ in tops)} of {len(tops)}:")
    for t, a, b, x, y in tops:
        if a != b:
            print(f"\n{t}\n  before [{x:.2f}] {texts[a].as_py()[:180]}\n  after  [{y:.2f}] {texts[b].as_py()[:180]}")


if __name__ == "__main__":
    {"label": lambda: label(int(sys.argv[2])), "train": train, "test": test}[sys.argv[1]]()
