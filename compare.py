"""Does a second embedding model earn its place? Blind test on fresh thoughts, 10 results each.

  compare.py eval/thoughts-2.txt             # judge; stop with q, run again to continue
  compare.py eval/thoughts-2.txt --report    # results so far

current: MiniLM's top 10. mixed: MiniLM and bge-small take turns until there are 10.
The rule, set before seeing any result: keep the second model only if mixed gets a yes
on at least 2 more thoughts than current.
"""
import argparse
import json
import pathlib
import textwrap

import numpy as np

from score import judge
from search import INDEX, ROOT, Embedder, load_rows, top

K, MARGIN = 10, 2
BGE = pathlib.Path.home() / ".cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots"
PREFIX = "Represent this sentence for searching relevant passages: "  # bge was trained with this on questions only


def embed_bge(thoughts):
    import torch
    from transformers import AutoModel, AutoTokenizer
    folder = next(BGE.glob("*"))
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModel.from_pretrained(folder, local_files_only=True).eval()
    with torch.inference_mode():
        inputs = tokenizer([PREFIX + t for t in thoughts], padding=True, return_tensors="pt")
        first = model(**inputs).last_hidden_state[:, 0]  # bge puts the meaning in the first token; MiniLM averages them all
        return torch.nn.functional.normalize(first, dim=1).numpy()


def nearest(path, queries):
    """Row numbers of the K closest texts to each query, reading the index in slices to save memory."""
    vectors = np.load(path, mmap_mode="r")
    scores = np.concatenate([vectors[i:i + 50000] @ queries.T for i in range(0, len(vectors), 50000)])
    return [top(scores[:, j], K).tolist() for j in range(len(queries))]


def find(thoughts):
    current = nearest(INDEX / "embeddings.npy", Embedder()(thoughts))
    second = nearest(ROOT / "data/index-bge/embeddings.npy", embed_bge(thoughts))
    table = load_rows()
    found = {}
    for thought, a, b in zip(thoughts, current, second):
        turns = list(dict.fromkeys(i for pair in zip(a, b) for i in pair))[:K]
        found[thought] = {name: [table.slice(i, 1).to_pylist()[0] for i in rows]
                          for name, rows in (("current", a), ("mixed", turns))}
    return found


def report(found, answers):
    done = [t for t in found if all((t, r["text"]) in answers for rs in found[t].values() for r in rs)]
    hits = {"current": 0, "mixed": 0}
    for t in done:
        print(f"\n{t}")
        for name, rows in found[t].items():
            yes = [(rank, r["text"]) for rank, r in enumerate(rows, 1) if answers[t, r["text"]]]
            hits[name] += bool(yes)
            print(f"  {name}: {len(yes)} yes")
            for rank, text in yes:
                print(f"    {rank:>2} {textwrap.shorten(text, 90)}")
    print(f"\n{len(done)} of {len(found)} judged. Thoughts with a yes in the top {K}: "
          f"current {hits['current']}, mixed {hits['mixed']}.")
    if len(done) == len(found):
        print("KEEP the second model" if hits["mixed"] - hits["current"] >= MARGIN else "DROP the second model")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("thoughts", type=pathlib.Path)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    lines = [line.strip() for line in args.thoughts.read_text().splitlines()]
    thoughts = [line for line in lines if line and not line.startswith("#")]
    results = ROOT / f"data/compare-{args.thoughts.stem}.json"
    if not results.exists():
        results.write_text(json.dumps(find(thoughts)))
    found = json.loads(results.read_text())
    file = ROOT / f"data/answers-compare-{args.thoughts.stem}.jsonl"
    saved = [json.loads(line) for line in file.open()] if file.exists() else []
    answers = {(a["thought"], a["text"]): a["yes"] for a in saved}
    if not args.report:
        judge(found, answers, file)
    report(found, answers)


if __name__ == "__main__":
    main()
