"""Central configuration. Every experiment is fully described by one YAML in configs/."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_DAI = ROOT / "data" / "dai"          # ASLLRP DAI 2 export (collection zips); gitignored, never commit
PROMPTS = ROOT / "prompts"
RESULTS = ROOT / "results"

# Non-manual markers modeled in Zhang et al. (CHI 2025), Module 1 — classified zero-shot.
NMM_LABELS = ["yes_no_question", "wh_question", "conditional", "negation"]


@dataclass
class RetrievalConfig:
    """Contribution 1: RAG-based few-shot example retrieval (replaces the paper's static pool)."""
    enabled: bool = False
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    k: int = 8
    index_path: str = "data/processed/example_pool.faiss"
    pool_path: str = "data/processed/example_pool.jsonl"
    # KATE (Liu et al. 2022) leaves ordering unexplored; we ablate it.
    order: str = "similarity_desc"  # similarity_desc | similarity_asc | random
    # Zhang et al.'s appendix anonymizes names -> pronouns before embedding (names hijack
    # similarity). Ablation knob; heuristic implementation in retrieval/anonymize.py.
    # When True, build the index with the SAME flag and point index_path at a distinct file.
    anonymize: bool = False


@dataclass
class ContextConfig:
    """Contribution 2: paragraph-level context buffer (the paper is sentence-isolated)."""
    enabled: bool = False
    window_before: int = 2
    window_after: int = 1
    include_prior_glosses: bool = True  # feed back our own confident prior outputs (cf. Sincan 2023)
    # "buffer" = the summer neighbouring-sentence window (buffer.py). "memory" = only what the
    # passage has set up so far: introduced names with their loci, and the ongoing topic
    # (memory.py). Memory never looks ahead, so window_after/window_before are unused there.
    mode: str = "buffer"


@dataclass
class LLMConfig:
    provider: str = "openai"           # openai | mistral | nvidia | deepseek | azure | open
    model: str = "gpt-4o-2024-05-13"   # paper's snapshot -- UNDEPLOYABLE on Azure since 2026-07
    temperature: float = 0.0           # IGNORED by reasoning models (gpt-5/o-series): they
                                       # accept only 1.0, so those runs are non-deterministic
    max_tokens: int = 512
    seed: int | None = 7
    reasoning_effort: str | None = "minimal"  # reasoning models only; "minimal" => 0 reasoning
                                              # tokens, which cuts billed output and variance
    # Ollama (provider="open") only: its RUNTIME context window defaults to ~2048 tokens
    # regardless of model capability, silently truncating large prompts (gap G4 multi-prompting
    # needs tens of thousands). None = Ollama's own default; set explicitly for large-shot runs.
    num_ctx: int | None = None


@dataclass
class ExperimentConfig:
    name: str = "baseline"
    dataset: str = "aslg_pc12"         # aslg_pc12 | ncslgr | asllrp | isl
    data_dir: str = "data/processed"   # holds example_pool.jsonl + test.jsonl; per-dataset subdir avoids clobbering
    n_examples: int | None = 200       # None = full split
    static_shots: int = 8              # used when retrieval is disabled
    # Paper's recovered "multi-prompting" (Phase A0): examples injected as repeated ASSISTANT
    # messages, `shot_batch_size` pairs per message. Enables the faithful ~1,474-static-shot
    # baseline the 8-shot comparator can't represent (open question #1). Off by default.
    shots_as_messages: bool = False
    shot_batch_size: int = 200
    constrain_vocab: bool = True       # flag OOV output against the pool's gloss vocabulary
    gloss_dictionary: str | None = None  # path to gloss_dictionary.json -> inject per-sentence
                                         # word->gloss prompt hints (paper's "limited vocab" condition)
    # When set, constrain_vocab reads THIS dictionary JSON's vocab list (real Sign Bank once
    # built — gap G5) instead of approximating vocab from the example pool. None = old pool
    # behavior, unchanged for every existing config (esp. aslg_pc12, which has no Sign Bank).
    vocab_dictionary_path: str | None = None
    # Hard version of `gloss_dictionary`: post-hoc rewrites each output token to the corpus's
    # preferred citation form when they share a lexical core, instead of only hinting it in the
    # prompt. Independent of `gloss_dictionary` — the index is built from the example pool's own
    # reference-gloss frequency (run_experiment.py), NOT from the dictionary's entries; the
    # dictionary-built version was measured harmful and dropped. Note this rewrite is scored by
    # BLEU-4/chrF but is very nearly invisible to sign-selection F1, which compares lexical cores
    # the snap preserves by construction (measured 2026-08-09: it changes 12–14% of tokens but
    # only 1.2–3.9% of their cores). See src/aslgloss/baseline/citation_form.py.
    snap_citation_form: bool = False
    # GenSL: the avatar's motion library index.json. Adds per-sentence hints of signs the avatar
    # can play and (snap_to_library) swaps unplayable output words for an unambiguous playable
    # one. sign_synonyms: optional JSON from scripts/build_sign_synonyms.py. See sign_library.py.
    sign_library: str | None = None
    sign_synonyms: str | None = None
    snap_to_library: bool = True
    snap_synonyms: bool = False        # also swap in synonym-file entries (risky; see sign_library.snap)
    gloss_prompt: str = "baseline_gloss.md"
    nmm_prompt: str = "baseline_nmm.md"
    llm: LLMConfig = field(default_factory=LLMConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    context: ContextConfig = field(default_factory=ContextConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        """Load a config YAML, routing the nested `llm`/`retrieval`/`context` blocks into their
        sub-dataclasses so one file fully specifies an experimental condition."""
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(
            **{k: v for k, v in raw.items() if k not in {"llm", "retrieval", "context"}},
            llm=LLMConfig(**raw.get("llm", {})),
            retrieval=RetrievalConfig(**raw.get("retrieval", {})),
            context=ContextConfig(**raw.get("context", {})),
        )
