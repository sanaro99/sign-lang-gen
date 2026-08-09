"""Build a FAISS index over the English side of the example pool.

CONTRIBUTION 1. Pattern from Lewis et al. (RAG, NeurIPS 2020): embed -> index ->
top-k -> generate. Our twist: we retrieve WORKED EXAMPLES (English-gloss pairs),
not knowledge passages. Justified by Liu et al. (KATE, DeeLIO 2022): semantically
similar examples beat random/static ones, often by a lot.

KATE's practical advice, which we act on:
  - the embedding model matters -> test more than one (see configs/)
  - ordering and diversity are unexplored -> run the ordering ablation
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..data.loaders import Example

# Written next to every index. A FAISS file is a bare matrix -- it records nothing about the text
# that produced it, so an index built from raw sentences and an index built from name-anonymized
# ones are indistinguishable on disk. That matters because `anonymize` is applied in TWO places
# that must agree: at index time (scripts/build_index.py) and at query time
# (retriever.ExampleRetriever.retrieve). Flip the config flag without rebuilding and you get an
# anonymized query searched against a raw index -- retrieval silently degrades to near-noise, no
# error, and the run still produces plausible numbers. The old defence was a docstring asking you
# to name the file "example_pool.anon.faiss"; a naming convention is not a guard.
SIDECAR_SUFFIX = ".meta.json"


def _sidecar(index_path: str | Path) -> Path:
    return Path(str(index_path) + SIDECAR_SUFFIX)


def embed(texts: list[str], model_name: str) -> np.ndarray:
    """Encode texts into L2-normalized float32 vectors so inner product == cosine similarity."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    vecs = model.encode(texts, batch_size=64, show_progress_bar=True,
                        convert_to_numpy=True, normalize_embeddings=True)
    return vecs.astype("float32")


def build_index(examples: list[Example], model_name: str, index_path: str | Path,
                anonymize: bool = False):
    """Embed the English side of the example pool, build a FAISS cosine index, and write it to disk.

    `anonymize` is NOT applied here -- the caller (scripts/build_index.py) has already replaced
    each example's text if it was requested, because the pool file itself must stay untouched so
    the retrieved SHOTS keep their original wording. It is recorded in the sidecar so a later
    query-time mismatch can be detected. Pass it whenever you pass anonymized examples in.
    """
    import faiss

    vecs = embed([e.text for e in examples], model_name)
    index = faiss.IndexFlatIP(vecs.shape[1])  # cosine sim, vectors are normalized
    index.add(vecs)
    index_path = Path(index_path)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))
    _sidecar(index_path).write_text(json.dumps({
        "embedding_model": model_name,
        "anonymize": bool(anonymize),
        "n_examples": len(examples),
    }, indent=2), encoding="utf-8")
    return index


def load_index(index_path: str | Path, expect_anonymize: bool | None = None,
               expect_model: str | None = None):
    """Load a FAISS index, refusing one that was built differently from how it is about to be used.

    Both mismatches this catches are silent by nature: the query still embeds, FAISS still returns
    k neighbours, and the run still finishes with numbers that look like results. An index built
    on raw text but queried with anonymized text is not a subtle degradation -- the two vector
    spaces disagree about what the sentence even says.

    Indexes built before the sidecar existed have no metadata; those warn rather than fail, since
    refusing to load them would break reproduction of already-reported runs.
    """
    import faiss

    meta_path = _sidecar(index_path)
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if expect_anonymize is not None and bool(meta["anonymize"]) != bool(expect_anonymize):
            raise SystemExit(
                f"{index_path} was built with anonymize={meta['anonymize']} but is being queried "
                f"with anonymize={expect_anonymize}. The query and the index would be in different "
                f"vector spaces and retrieval would degrade to near-noise WITHOUT erroring. "
                f"Rebuild it: python scripts/build_index.py --config <the config for this run>."
            )
        if expect_model is not None and meta["embedding_model"] != expect_model:
            raise SystemExit(
                f"{index_path} was built with {meta['embedding_model']!r} but is being queried with "
                f"{expect_model!r}. Different encoders produce incomparable vectors. Rebuild it."
            )
    elif expect_anonymize is not None:
        print(f"  ! {index_path} predates build provenance ({meta_path.name} missing) -- cannot "
              f"verify it was built with anonymize={expect_anonymize} and the same encoder. "
              f"Rebuild to remove the doubt.")
    return faiss.read_index(str(index_path))
