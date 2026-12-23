"""Judge each method's top 5 for every thought, then see which method passes.

  score.py                    # judge eval/thoughts.txt; stop with q, run again to continue
  score.py --report           # results so far, without judging
  score.py eval/smoke.txt     # same, on another file (answers are kept apart)

Judging is blind: both methods' results are mixed together in random order, and you
only see which method found what in the report. Otherwise you'd favor the one you expect to win.
"""
import argparse
import json
import pathlib
import random
import textwrap

from search import METHODS, ROOT, describe, load_rows, top

K = 5
BAR, GOAL = 12, 20


def find(thoughts):
    """thought -> method -> its top 5 rows, best first."""
    table = load_rows()
    found = {t: {} for t in thoughts}
    for name, method in METHODS.items():
        engine = method()
        for t in thoughts:
            scores = engine.scores(t)
            found[t][name] = [table.slice(int(i), 1).to_pylist()[0] for i in top(scores, K) if scores[i] > 0]
    return found


def judge(found, answers, file):
    for n, (thought, methods) in enumerate(found.items(), 1):
        rows = {r["text"]: r for rs in methods.values() for r in rs}  # a row both methods found is asked once
        todo = [r for text, r in rows.items() if (thought, text) not in answers]
        random.shuffle(todo)
        if not todo:
            continue
        print(f"\n{'=' * 80}\nThought {n} of {len(found)}: {thought}\n")
        for i, row in enumerate(todo, 1):
            print(textwrap.fill(f"{i}. {row['text']}", 80, subsequent_indent="   "))
            print(f"   -- {describe(row)}\n")
        while True:
            typed = input(f'"{thought}"\nWhich are "yes, that\'s it"? Numbers like 2 5, Enter for none, q to stop: ').strip().lower()
            if typed == "q":
                return
            picks = typed.replace(",", " ").split()
            if all(p.isdecimal() and 1 <= int(p) <= len(todo) for p in picks):
                break
            print(f"Just numbers from 1 to {len(todo)}.")
        with file.open("a") as f:
            for i, row in enumerate(todo, 1):
                yes = str(i) in picks
                answers[thought, row["text"]] = yes
                f.write(json.dumps({"thought": thought, "text": row["text"], "id": row["id"], "yes": yes}) + "\n")


def report(found, answers):
    done = [t for t in found if all((t, r["text"]) in answers for rs in found[t].values() for r in rs)]
    hit = {name: [] for name in METHODS}
    quote_hit = {name: 0 for name in METHODS}
    for t in done:
        print(f"\n{t}")
        for name, rows in found[t].items():
            yes = [r for r in rows if answers[t, r["text"]]]
            if yes:
                hit[name].append(t)
                quote_hit[name] += any(r["kind"] != "summary" for r in yes)
            print(f"  {name}")
            for rank, r in enumerate(rows, 1):
                print(f"    {rank} {'YES' if answers[t, r['text']] else ' - '} {textwrap.shorten(r['text'], 90)}")
    print(f"\n{len(done)} of {len(found)} thoughts fully judged. The bar: {BAR} of {GOAL}.")
    for name in METHODS:
        verdict = "PASS" if len(hit[name]) >= BAR else "not there" if len(done) >= GOAL else "not finished"
        print(f"  {name:<6} {len(hit[name])} with a yes in the top {K} ({quote_hit[name]} without study-guide summaries): {verdict}")
    a, b = (set(hit[name]) for name in METHODS)
    first, second = METHODS
    print(f"  both {len(a & b)}, only {first} {len(a - b)}, only {second} {len(b - a)}, neither {len(done) - len(a | b)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("thoughts", nargs="?", type=pathlib.Path, default=ROOT / "eval/thoughts.txt")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    lines = [line.strip() for line in args.thoughts.read_text().splitlines()]
    thoughts = [line for line in lines if line and not line.startswith("#")]
    file = ROOT / f"data/answers-{args.thoughts.stem}.jsonl"
    saved = [json.loads(line) for line in file.open()] if file.exists() else []
    answers = {(a["thought"], a["text"]): a["yes"] for a in saved}
    found = find(thoughts)
    if not args.report:
        judge(found, answers, file)
    report(found, answers)


if __name__ == "__main__":
    main()
