"""Module 1, part 1: English text -> ASL gloss.

Re-implemented from Zhang et al. (CHI 2025) §3.1 + Appendix B. No Apple code exists.

Baseline behaviour (paper-faithful): a large STATIC set of in-context English-gloss
example pairs. The paper used ~1,474-1,494 pairs (80% split of their ASLLRP set) and,
because that exceeds the usable context window, resorted to "multi-prompting" —
batching examples and prompting iteratively.

That workaround is exactly what our RAG layer removes: retrieve the top-k most similar
examples per input instead of shipping the whole pool. Set `retriever` to enable it.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from ..config import PROMPTS, ROOT
from ..data.loaders import Example
from ..llm import LLMClient
from .citation_form import snap_hypothesis
from .sign_library import HINT_HEADING, SignLibrary, is_notation
from .vocab import oov_tokens

_WORD = re.compile(r"[A-Za-z]+")

logger = logging.getLogger(__name__)


def resolve_prompt(name: str):
    """Resolve a prompt file: tracked `prompts/` first, then repo-root-relative.

    The fallback lets a config point at a gitignored faithful transcription of the paper's
    prompt wording (e.g. `data/paper_src/prompts/gloss_faithful.md`) without committing paper
    text — open team decision #6 in docs/decision_log.md. Raises if neither exists.
    """
    for candidate in (PROMPTS / name, ROOT / name):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Prompt {name!r} not found in {PROMPTS} or under {ROOT}. If this is a faithful "
        "paper-prompt transcription, it lives gitignored under data/paper_src/ on the machine "
        "that mined the TeX source (docs/primary_source_findings.md §2)."
    )


@dataclass
class GlossResult:
    text: str
    gloss: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    cost_usd: float
    n_shots: int
    oov: list[str]
    context_used: str | None = None
    snapped_tokens: int = 0
    library_swaps: list = field(default_factory=list)      # [{"from", "to", "how"}] (sign_library)
    library_unplayable: list = field(default_factory=list)  # tokens the avatar still cannot play


def format_shots(examples: list[Example]) -> str:
    """Render in-context examples as alternating 'English:' / 'Gloss:' blocks for the prompt."""
    return "\n\n".join(f"English: {e.text}\nGloss: {e.gloss}" for e in examples)


class GlossGenerator:
    def __init__(self, llm: LLMClient, static_shots: list[Example] | None = None,
                 retriever=None, context_builder=None, vocab: set[str] | None = None,
                 glossary: dict[str, list[str]] | None = None,
                 citation_index: dict[str, str] | None = None,
                 prompt_file: str = "baseline_gloss.md",
                 shots_as_messages: bool = False, shot_batch_size: int = 200,
                 sign_library: SignLibrary | None = None, snap_to_library: bool = True,
                 snap_synonyms: bool = False):
        """Assemble the generator. `retriever` and `context_builder` are the pluggable
        extension points: both None reproduces the paper-faithful, sentence-isolated baseline;
        supplying a retriever enables Contribution 1 (RAG) and a context_builder enables
        Contribution 2 (paragraph context). `vocab`, when given, is used to flag OOV output.
        `glossary` (word -> permitted gloss tokens) injects per-sentence dictionary hints into
        the prompt — our stand-in for the paper's "limited vocabulary" condition. `citation_index`
        (lexical core -> preferred citation-form gloss token, from `citation_form.py`) is the
        HARD version of that same idea: a post-hoc rewrite applied to the model's raw output
        rather than a prompt hint it's free to ignore. See citation_form.py's module docstring.

        `shots_as_messages` switches to the paper's recovered "multi-prompting" structure
        (gap G4): examples are injected as repeated ASSISTANT messages, `shot_batch_size` pairs
        per message, instead of inlined into the user prompt. This is what makes a faithful
        ~1,474-static-shot baseline runnable. See docs/primary_source_findings.md §2.

        `sign_library` (GenSL): the glosses the avatar can play. Adds per-sentence hints of
        playable signs to the prompt and, with `snap_to_library`, swaps unplayable output words
        for an unambiguous playable one after generation. See sign_library.py.
        """
        self.llm = llm
        self.static_shots = static_shots or []
        self.retriever = retriever              # contribution 1 — None => paper-style static
        self.context_builder = context_builder  # contribution 2 — None => sentence-isolated
        self.vocab = vocab
        self.glossary = glossary
        self.citation_index = citation_index
        self.sign_library = sign_library
        self.snap_to_library = snap_to_library
        self.snap_synonyms = snap_synonyms
        self.shots_as_messages = shots_as_messages
        self.shot_batch_size = max(1, shot_batch_size)
        self.system = resolve_prompt(prompt_file).read_text(encoding="utf-8")

    def _glossary_block(self, text: str) -> str | None:
        """Word->gloss dictionary lines for the words of this sentence (first-seen order)."""
        if not self.glossary:
            return None
        words = dict.fromkeys(w.lower() for w in _WORD.findall(text))
        lines = [f"{w} -> {' | '.join(self.glossary[w])}" for w in words if w in self.glossary]
        return "\n".join(lines) or None

    def _shots(self, text: str) -> list[Example]:
        """Pick the in-context examples: retrieved top-k if a retriever is set, else the static set."""
        if self.retriever is not None:
            return self.retriever.retrieve(text)
        return self.static_shots

    def generate(self, example: Example, prior_glosses: dict | None = None) -> GlossResult:
        """Gloss one sentence.

        Builds the prompt (examples + optional discourse context + target), calls the LLM, keeps
        only the first output line (stripping a leading 'Gloss:'), and flags OOV tokens. `prior_glosses`
        maps (doc_id, sent_idx) -> earlier gloss so the context buffer can feed back our own outputs.
        Returns a GlossResult with the gloss plus token/latency/cost accounting.
        """
        shots = self._shots(example.text)

        context_block = None
        if self.context_builder is not None:
            context_block = self.context_builder.build(example, prior_glosses=prior_glosses)

        # The glossary is per-sentence, so it goes with the target parts rather than beside the
        # examples — that way it still reaches the model under multi-prompting, where the examples
        # are split off into separate assistant messages.
        target_parts = []
        glossary_block = self._glossary_block(example.text)
        if glossary_block:
            target_parts.append(
                "### Dictionary (known signs for words in this sentence — prefer these "
                f"tokens; fingerspell fs-WORD if no sign exists)\n{glossary_block}")
        if self.sign_library is not None:
            hints = self.sign_library.hint_block(example.text)
            if hints:
                target_parts.append(f"{HINT_HEADING}\n{hints}")
        if context_block:
            target_parts.append(
                f"### Surrounding discourse (for disambiguation only — do NOT gloss this)\n{context_block}")
        target_parts.append(f"### Translate this sentence\nEnglish: {example.text}\nGloss:")

        if self.shots_as_messages:
            # Paper's multi-prompting: examples as repeated assistant messages, one per batch.
            messages = [{"role": "system", "content": self.system}]
            for i in range(0, len(shots), self.shot_batch_size):
                messages.append({"role": "assistant",
                                 "content": format_shots(shots[i:i + self.shot_batch_size])})
            messages.append({"role": "user", "content": "\n\n".join(target_parts)})
            r = self.llm.complete_messages(messages)
        else:
            user = "\n\n".join([f"### Examples\n{format_shots(shots)}", *target_parts])
            r = self.llm.complete(self.system, user)
        lines = r.text.replace("Gloss:", "").strip().splitlines() if r.text else []
        gloss = lines[0].strip() if lines else ""
        if len(lines) > 1:
            # Multi-line output means the model ignored the single-line instruction; we keep only
            # the first line, which can silently truncate a gloss — surface it (ROADMAP hardening).
            logger.warning("Multi-line gloss output (%d lines); keeping first. text=%r first=%r",
                           len(lines), example.text[:80], gloss[:120])
        if not gloss:
            logger.warning("Empty gloss output for text=%r", example.text[:80])

        snapped_tokens = 0
        if gloss and self.citation_index:
            gloss, snapped_tokens = snap_hypothesis(gloss, self.citation_index)

        swaps, unplayable = [], []
        if gloss and self.sign_library is not None:
            if self.snap_to_library:
                gloss, made, unplayable = self.sign_library.snap(gloss, synonyms=self.snap_synonyms)
                swaps = [m.to_dict() for m in made]
            else:
                unplayable = [t for t in gloss.split()
                              if not self.sign_library.playable(t) and not is_notation(t)]

        return GlossResult(
            text=example.text,
            gloss=gloss,
            prompt_tokens=r.prompt_tokens,
            completion_tokens=r.completion_tokens,
            latency_s=r.latency_s,
            cost_usd=r.cost_usd,
            n_shots=len(shots),
            oov=oov_tokens(gloss, self.vocab) if self.vocab else [],
            context_used=context_block,
            snapped_tokens=snapped_tokens,
            library_swaps=swaps,
            library_unplayable=unplayable,
        )
