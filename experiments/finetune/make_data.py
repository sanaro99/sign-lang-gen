"""Build the training set for a fine-tuned English -> ASL gloss model.

    python experiments/finetune/make_data.py \
        --pool data/processed/asllrp_strat/example_pool.jsonl data/processed/ncslgr/example_pool.jsonl \
               data/processed/ncslgr/test.jsonl \
        --test data/processed/asllrp_strat/test.jsonl \
        --reserved ../signir/reports/heldout-v1/manifest.json \
        --out data/finetune/run-01 --write-final-test

Writes train.jsonl and val.jsonl (chat messages), stats.json (counts only, no sentences) and, with
--write-final-test, final/ (the reserved documents, as a run_experiment.py data folder).

What it guards against:
  - Test sentences in training: rows with the same English as a test sentence, or nearly the same words
    (word overlap >= --near-dup), are dropped. The processed folders are overlapping views of one corpus,
    so another folder's pool can hold this folder's test sentences.
  - Reserved documents in training: SignIR's sealed groups are dropped, and so is any other row with the
    same or nearly the same English. They are the only pairs this translator has never been tuned on.
  - Prompt drift: each training prompt is the one GlossGenerator really sends, so the trained model can be
    scored by run_experiment.py and used by the GenSL service unchanged. By default that is the bare sentence.
    With --examples K it also carries the K most similar training pairs, and with --sign-library the hints of
    signs the avatar can play, as GenSL sends them. Serve the model with the same parts it was trained with.
  - Answers leaking through the examples: a row never sees itself, the same English, or its own document.

The corpora are research-only: --out must be under a gitignored folder (data/), and stays on this machine.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from aslgloss.baseline import GlossGenerator
from aslgloss.baseline.sign_library import SignLibrary
from aslgloss.config import ROOT
from aslgloss.data.loaders import Example, load_example_pool, save_example_pool
from aslgloss.retrieval.anonymize import anonymize_text
from aslgloss.retrieval.index import embed


def norm(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def group_key(source: str, doc_id: str | None) -> str:
    """The document group of a row. Must stay equal to signir/heldout.py group_key, which named the
    reserved groups: NCSLGR files of one story share a key."""
    if source != "ncslgr":
        return f"asllrp:{doc_id}"
    key = re.sub(r"(?:_\d+)*_?(?:master|slave\d*)?_small(?:_\d+)?$", "", doc_id or "")
    return f"ncslgr:{re.sub(r'_[0-9]+$', '', key)}"


class NearDuplicates:
    """Finds sentences whose word sets overlap an excluded sentence's by at least `threshold` (Jaccard)."""

    def __init__(self, texts, threshold: float):
        self.threshold = threshold
        self.exact = {norm(t) for t in texts}
        self.sets = [set(n.split()) for n in self.exact if n]

    def __contains__(self, text: str) -> bool:
        n = norm(text)
        if n in self.exact:
            return True
        words = set(n.split())
        return any(len(words & s) >= self.threshold * len(words | s) for s in self.sets)


class PromptCapture:
    """Stands in for the model and keeps the messages GlossGenerator would have sent."""

    def complete(self, system, user):
        self.messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return SimpleNamespace(text="X", prompt_tokens=0, completion_tokens=0, latency_s=0.0, cost_usd=0.0)


class OtherDocuments:
    """The k pairs of `pool` most like a sentence, never from its own document or with the same English.
    Finds them the way ExampleRetriever does (names removed, cosine, most similar first)."""

    def __init__(self, pool: list[Example], rows: list[Example], k: int, model: str):
        self.pool, self.k = pool, k
        texts = list(dict.fromkeys(e.text for e in [*pool, *rows]))
        vectors = dict(zip(texts, embed([anonymize_text(t) for t in texts], model)))
        self.vectors, self.matrix = vectors, np.stack([vectors[e.text] for e in pool])
        self.groups = [group_key(e.source, e.doc_id) for e in pool]
        self.norms = [norm(e.text) for e in pool]
        self.row: Example | None = None

    def retrieve(self, query: str) -> list[Example]:
        own, same = group_key(self.row.source, self.row.doc_id), norm(query)
        order = np.argsort(-(self.matrix @ self.vectors[query]), kind="stable")
        return [self.pool[i] for i in order if self.groups[i] != own and self.norms[i] != same][:self.k]


def to_messages(example: Example, generator: GlossGenerator) -> dict:
    if generator.retriever is not None:
        generator.retriever.row = example
    generator.generate(Example(text=example.text, gloss=""))
    return {"messages": [*generator.llm.messages, {"role": "assistant", "content": example.gloss}]}


def select(rows: list[Example], test: list[Example], reserved: set[str],
           near_dup: float) -> tuple[list[Example], list[Example], Counter]:
    """(training rows, reserved rows, counts of what was dropped and why)."""
    kept, dropped, seen = [], Counter(), set()
    final = list({(norm(e.text), e.gloss): e for e in rows
                  if group_key(e.source, e.doc_id) in reserved}.values())
    near_test = NearDuplicates([e.text for e in test], near_dup)
    near_final = NearDuplicates([e.text for e in final], near_dup)
    for e in rows:
        key = (norm(e.text), e.gloss)
        if group_key(e.source, e.doc_id) in reserved:
            dropped["reserved_document"] += 1
        elif not key[0] or not e.gloss.strip():
            dropped["empty"] += 1
        elif key in seen:
            dropped["repeat"] += 1
        elif e.text in near_test:
            dropped["same_as_test"] += 1
        elif e.text in near_final:
            dropped["same_as_reserved"] += 1
        else:
            seen.add(key)
            kept.append(e)
    return kept, final, dropped


def split_by_document(rows: list[Example], frac: float, seed: int) -> tuple[list[Example], list[Example]]:
    """Hold out whole documents for validation, so the stopping point is not chosen on familiar stories."""
    groups: dict[str, list[Example]] = {}
    for e in rows:
        groups.setdefault(group_key(e.source, e.doc_id), []).append(e)
    names = sorted(groups)
    random.Random(seed).shuffle(names)
    val_names, n = set(), 0
    for name in names:
        if n >= frac * len(rows):
            break
        if n + len(groups[name]) <= 2 * frac * len(rows):  # skip a document that would swallow the split
            val_names.add(name)
            n += len(groups[name])
    # The same English can occur in two documents: keep it out of training if validation has it.
    val = [e for name in names if name in val_names for e in groups[name]]
    val_texts = {norm(e.text) for e in val}
    train = [e for name in names if name not in val_names for e in groups[name] if norm(e.text) not in val_texts]
    if not train or not val:
        raise SystemExit(f"Cannot split {len(rows)} rows from {len(groups)} documents into train and validation")
    return train, val


def check_private(out: Path) -> None:
    """Refuse an output folder inside the repository that git does not ignore."""
    out, root = out.resolve(), ROOT.resolve()
    if out.is_relative_to(root) and not out.is_relative_to(root / "data"):
        raise SystemExit(f"{out} is inside the repository but not under data/: corpus text must stay out of git")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pool", nargs="+", required=True, help="JSONL files of English-gloss pairs to train on")
    p.add_argument("--test", nargs="+", required=True, help="JSONL files whose sentences must not be trained on")
    p.add_argument("--reserved", required=True, help="SignIR's reports/heldout-v1/manifest.json")
    p.add_argument("--out", required=True)
    p.add_argument("--prompt", default="finetuned_gloss.md")
    p.add_argument("--examples", type=int, default=0, help="similar training pairs to put in every prompt")
    p.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--sign-library", help="the avatar's motion library index.json: adds its hints to every prompt")
    p.add_argument("--sign-synonyms", help="synonyms.json for the hints, if the service uses one")
    p.add_argument("--val-frac", type=float, default=0.08)
    p.add_argument("--near-dup", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--write-final-test", action="store_true",
                   help="also write the reserved pairs as final/. Score them once, with the finished model")
    return p


def main() -> None:
    args = build_parser().parse_args()

    out = Path(args.out)
    check_private(out)
    if out.exists():
        raise SystemExit(f"{out} exists; give a new folder")
    rows = [e for f in args.pool for e in load_example_pool(f)]
    test = [e for f in args.test for e in load_example_pool(f)]
    reserved = set(json.loads(Path(args.reserved).read_text(encoding="utf-8"))["reserved_groups"])
    kept, final, dropped = select(rows, test, reserved, args.near_dup)
    train, val = split_by_document(kept, args.val_frac, args.seed)

    retriever = OtherDocuments(train, train + val, args.examples, args.embedding_model) if args.examples else None
    library = SignLibrary.from_motion_index(args.sign_library, args.sign_synonyms) if args.sign_library else None
    generator = GlossGenerator(llm=PromptCapture(), prompt_file=args.prompt, retriever=retriever, sign_library=library)
    out.mkdir(parents=True)
    hashes, longest = {}, 0
    for name, part in (("train", train), ("val", val)):
        path = out / f"{name}.jsonl"
        messages = [to_messages(e, generator) for e in part]
        longest = max(longest, *(sum(len(m["content"]) for m in r["messages"]) for r in messages))
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in messages), encoding="utf-8")
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if args.write_final_test:
        save_example_pool(train + val, out / "final" / "example_pool.jsonl")
        save_example_pool(final, out / "final" / "test.jsonl")
    stats = {"read": len(rows), "dropped": dict(dropped), "train": len(train), "val": len(val),
             "trainBySource": dict(Counter(e.source for e in train)), "reservedPairs": len(final),
             "prompt": args.prompt, "promptSha256": hashlib.sha256(generator.system.encode()).hexdigest()[:12],
             "examples": args.examples, "signLibraryGlosses": len(library.glosses) if library else 0,
             "longestRowChars": longest,
             "nearDup": args.near_dup, "seed": args.seed, "sha256": hashes}
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
