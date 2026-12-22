"""Build both search indexes over the same rows and report what they cost.

  index.py 50000    a random 50,000 rows
  index.py          every row

Writes data/index/: rows.parquet, bm25.npz + vocab.txt, embeddings.npy
"""
import array
import collections
import pathlib
import re
import resource
import sys
import time

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoModel, AutoTokenizer

from search import INDEX, ROOT, words

MODEL = next(pathlib.Path.home().glob(".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/*"))

PASSAGE = 900  # characters; about 200 tokens, so MiniLM (256 tokens) reads all of it


def passages(text):
    """Split a long summary into pieces at sentence ends."""
    piece = ""
    for sentence in re.split(r"(?<=[.!?]) +", text):
        if piece and len(piece) + len(sentence) > PASSAGE:
            yield piece
            piece = ""
        piece = f"{piece} {sentence}".strip()
    yield piece


def build_bm25(texts):
    vocab, postings_word, postings_row, postings_count = {}, array.array("i"), array.array("i"), array.array("i")
    lengths = np.zeros(len(texts), np.int32)
    for i, text in enumerate(texts):
        found = collections.Counter(words(text))
        lengths[i] = sum(found.values())
        for word, count in found.items():
            postings_word.append(vocab.setdefault(word, len(vocab)))
            postings_row.append(i)
            postings_count.append(count)
    word = np.frombuffer(postings_word, np.int32)
    order = np.argsort(word, kind="stable")  # group by word: this is the "inversion"
    starts = np.concatenate([[0], np.cumsum(np.bincount(word, minlength=len(vocab)))])
    np.savez(INDEX / "bm25.npz", starts=starts, lengths=lengths, rows=np.frombuffer(postings_row, np.int32)[order],
             counts=np.minimum(np.frombuffer(postings_count, np.int32)[order], 65535).astype(np.uint16))
    (INDEX / "vocab.txt").write_text("\n".join(vocab))


def build_embeddings(texts, batch=64):
    """Same model and same vectors as search.Embedder, but on the Mac's GPU: about 1,000 texts a second, not 180."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL, local_files_only=True).to("mps").eval().half()
    out = np.lib.format.open_memmap(INDEX / "embeddings.npy", "w+", np.float32, (len(texts), 384))
    order = np.argsort([len(t) for t in texts], kind="stable")  # similar lengths together, so little padding is wasted
    batches = [order[i:i + batch] for i in range(0, len(order), batch)]
    np.random.default_rng(0).shuffle(batches)  # mix short and long batches, so the time estimate is honest
    start = time.time()
    for n, rows in enumerate(batches, 1):
        with torch.inference_mode():
            inputs = tokenizer([texts[i] for i in rows], padding=True, truncation=True, max_length=256,
                               return_tensors="pt").to("mps")
            tokens = model(**inputs).last_hidden_state.float()
            mask = inputs["attention_mask"][..., None].float()
            vectors = (tokens * mask).sum(1) / mask.sum(1)  # average the word vectors
            out[rows] = torch.nn.functional.normalize(vectors, dim=1).cpu().numpy()
        if n % 1000 == 0:
            done = time.time() - start
            print(f"  {n * batch:,} rows, {done:.0f}s, about {done / n * (len(batches) - n):.0f}s left", flush=True)
    out.flush()


def main():
    limit = f"order by hash(id) limit {int(sys.argv[1])}" if len(sys.argv) > 1 else ""
    INDEX.mkdir(parents=True, exist_ok=True)
    db = duckdb.connect()
    db.execute("set memory_limit='1GB'")
    db.execute("set preserve_insertion_order=false")
    table = db.sql(f"select * from '{ROOT}/data/rows.parquet' {limit}").to_arrow_table()
    db.close()
    picked = [(i, p) for i, (kind, text) in enumerate(zip(table["kind"].to_pylist(), table["text"].to_pylist()))
              for p in (passages(text) if kind == "summary" else [text])]
    texts = [p for _, p in picked]
    rows = table.take(pa.array([i for i, _ in picked]))
    rows = rows.set_column(rows.schema.get_field_index("text"), "text", pa.array(texts))
    pq.write_table(rows, INDEX / "rows.parquet")
    print(f"{table.num_rows:,} rows -> {len(texts):,} searchable texts")
    del table, picked, rows

    for name, build, files in [("bm25", build_bm25, ["bm25.npz", "vocab.txt"]), ("embed", build_embeddings, ["embeddings.npy"])]:
        start = time.time()
        build(texts)
        disk = sum((INDEX / f).stat().st_size for f in files) / 1e6
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        print(f"{name}: {time.time() - start:.1f}s to build, {disk:.0f} MB on disk, {peak:.0f} MB peak memory so far")


if __name__ == "__main__":
    main()
