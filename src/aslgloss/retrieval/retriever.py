"""Top-k retrieval of in-context examples. CONTRIBUTION 1."""
from __future__ import annotations

import random

from ..data.loaders import Example
from .anonymize import anonymize_text
from .index import load_index
from .select import greedy_set_cover

SELECTIONS = ("topk", "setcover")


class ExampleRetriever:
    def __init__(self, pool: list[Example], index_path: str, model_name: str,
                 k: int = 8, order: str = "similarity_desc", anonymize: bool = False,
                 selection: str = "topk", candidate_depth: int = 200):
        from sentence_transformers import SentenceTransformer

        if selection not in SELECTIONS:
            raise ValueError(f"unknown selection {selection!r}; expected one of {SELECTIONS}")
        self.pool = pool
        # Fails loudly if this index was not built the way this retriever queries it.
        self.index = load_index(index_path, expect_anonymize=anonymize,
                                expect_model=model_name)
        self.encoder = SentenceTransformer(model_name)
        self.k = k
        self.order = order
        # Names -> pronouns before embedding (Zhang et al. appendix; names hijack similarity).
        # The index must have been built with the same flag (build_index.py --config <same yaml>).
        self.anonymize = anonymize
        # `topk` = cosine top-k, byte-identical to the shipped path. `setcover` reranks the first
        # `candidate_depth` hits for query-word coverage (select.py). Default keeps every existing
        # config, and every run already in results/, on the old path.
        self.selection = selection
        self.candidate_depth = max(k, candidate_depth)

    def retrieve(self, query: str) -> list[Example]:
        """Return the top-k example pairs most similar to `query` (cosine via a normalized-vector
        FAISS index). `order` reorders the hits for the KATE ablation: `similarity_desc` keeps
        most-similar first, `similarity_asc` reverses so the nearest sits last (closest to the query),
        `random` shuffles. With `anonymize`, the query is name-anonymized for embedding only —
        the returned examples keep their original text.

        Under `selection="setcover"` the search goes `candidate_depth` deep and the k shots are
        chosen for joint coverage of the query's content words instead of taken off the top; the
        candidate texts are anonymized on the same terms as the query, so the word matching runs
        in the same space the coverage measurement did. `order` is applied afterwards either way.
        """
        if self.anonymize:
            query = anonymize_text(query)
        q = self.encoder.encode([query], convert_to_numpy=True,
                                normalize_embeddings=True).astype("float32")
        depth = self.k if self.selection == "topk" else self.candidate_depth
        scores, idx = self.index.search(q, depth)
        cand = [(int(i), float(s)) for i, s in zip(idx[0], scores[0]) if i != -1]

        if self.selection == "setcover":
            texts = [anonymize_text(self.pool[i].text) if self.anonymize else self.pool[i].text
                     for i, _ in cand]
            picks = greedy_set_cover(query, texts, self.k, [s for _, s in cand])
            cand = [cand[p] for p in picks]
        hits = [self.pool[i] for i, _ in cand]

        if self.order == "similarity_asc":
            # most-similar example placed LAST, i.e. nearest the query. Ablation, cf. KATE.
            hits = list(reversed(hits))
        elif self.order == "random":
            random.shuffle(hits)
        return hits
