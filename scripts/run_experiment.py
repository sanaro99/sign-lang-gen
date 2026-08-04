"""Run one experimental condition end to end and write a manifest.

Every run writes results/<run_id>/manifest.json with the git SHA, prompt hash, model
snapshot, config, seed, token counts, and cost. A result without a manifest is not a result.
"""
import argparse
import dataclasses
import hashlib
import json
import subprocess
from datetime import datetime, timezone

from openai import BadRequestError

from aslgloss.baseline import (
    GlossGenerator,
    NMMClassifier,
    build_gloss_vocab,
    load_dictionary_vocab,
    load_gloss_dictionary,
)
from aslgloss.config import RESULTS, ExperimentConfig
from aslgloss.context import ParagraphContextBuffer
from aslgloss.data import build_paragraphs, load_example_pool
from aslgloss.evaluation import tag_errors
from aslgloss.llm import PRICING, BudgetExceeded, BudgetGuard, LLMClient
from aslgloss.retrieval import ExampleRetriever


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _prompt_hash(name: str) -> str:
    # resolve_prompt allows gitignored faithful-prompt transcriptions outside prompts/ (gap G4);
    # the hash still lands in the manifest either way — a result without a prompt hash is not a result.
    from aslgloss.baseline.gloss import resolve_prompt
    return hashlib.sha256(resolve_prompt(name).read_bytes()).hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    # Optional overrides (do not mutate the tracked YAML): run cheaply/locally without editing configs.
    ap.add_argument("--provider", help="override llm.provider (e.g. 'open' for a local Ollama model)")
    ap.add_argument("--model", help="override llm.model (e.g. 'gemma3:4b')")
    ap.add_argument("--num-ctx", type=int,
                    help="override llm.num_ctx (context window, for OpenAI-compat backends "
                         "that honor it, e.g. vLLM). Ollama's /v1 endpoint IGNORES this field — "
                         "for Ollama, set OLLAMA_CONTEXT_LENGTH=<n> when starting `ollama serve` "
                         "instead; see llm/client.py docstring)")
    ap.add_argument("--n-examples", type=int, help="override n_examples (smaller = faster/cheaper)")
    ap.add_argument("--reasoning-effort",
                    help="override llm.reasoning_effort. With --provider/--model this makes a "
                         "model swap fully expressible from the CLI, so a new model does NOT "
                         "need a new config file: reasoning families need their own vocabulary "
                         "('none' for gpt-oss, 'minimal' for gpt-5) and that was the last field "
                         "forcing a duplicate. See configs/README.md.")
    ap.add_argument("--seed", type=int,
                    help="override llm.seed. Repeated runs for a variance estimate must VARY this: "
                         "repeating an identical seed on a deterministic backend measures nothing "
                         "and would report SD=0 as if decoding variance did not exist. The run_id "
                         "records the seed so repetitions stay distinguishable.")
    ap.add_argument("--tag", help="suffix appended to run_id, to keep repetitions apart on disk")
    ap.add_argument("--no-nmm", action="store_true",
                    help="skip the NMM classifier call (halves LLM calls; NMM is not scored without "
                         "gold labels anyway). Use for cheap/low-thermal gloss-only runs.")
    ap.add_argument("--max-cost-usd", type=float, default=5.0,
                    help="hard spend cap for paid providers (default $5). The run stops and keeps "
                         "partial results rather than exceeding it. 0 disables (local models cost 0).")
    ap.add_argument("--max-rpm", type=float, default=None,
                    help="cap outgoing requests per minute (e.g. 3 for a tight free-tier limit). "
                         "Retries count against it. Default: uncapped.")
    ap.add_argument("--allow-unpriced", action="store_true",
                    help="run a PAID model that has no aslgloss.llm.client.PRICING entry. Cost "
                         "will be recorded as $0.00 and --max-cost-usd will enforce NOTHING. "
                         "Without this flag such a run is refused before any request is sent. "
                         "Prefer adding the rate from your billing page.")
    ap.add_argument("--dry-run", action="store_true",
                    help="price the run from a single sentence, print the projected total, and exit "
                         "without spending the rest. Use before any paid run.")
    args = ap.parse_args()

    cfg = ExperimentConfig.from_yaml(args.config)
    if args.provider:
        cfg.llm.provider = args.provider
    if args.model:
        cfg.llm.model = args.model
    if args.num_ctx:
        cfg.llm.num_ctx = args.num_ctx
    if args.n_examples is not None:
        cfg.n_examples = args.n_examples
    if args.seed is not None:
        cfg.llm.seed = args.seed
    if args.reasoning_effort:
        cfg.llm.reasoning_effort = args.reasoning_effort
    run_id = f"{cfg.name}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    if args.tag:
        run_id = f"{run_id}_{args.tag}"
    out_dir = RESULTS / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    pool = load_example_pool(f"{cfg.data_dir}/example_pool.jsonl")
    test = load_example_pool(f"{cfg.data_dir}/test.jsonl")
    if cfg.n_examples:
        test = test[: cfg.n_examples]

    paragraphs = build_paragraphs(test, size=5)  # assigns doc_id / sent_idx in place
    if not cfg.constrain_vocab:
        vocab = None
    elif cfg.vocab_dictionary_path:
        vocab = load_dictionary_vocab(cfg.vocab_dictionary_path)
    else:
        vocab = build_gloss_vocab(pool)
    glossary = load_gloss_dictionary(cfg.gloss_dictionary) if cfg.gloss_dictionary else None

    llm = LLMClient(**dataclasses.asdict(cfg.llm), max_rpm=args.max_rpm,
                    allow_unpriced=args.allow_unpriced)
    if llm.limiter.enabled:
        # Two calls per sentence unless --no-nmm, and the throttle dominates wall time — say
        # up front how long this will actually take rather than letting it look hung.
        calls = len(test) * (1 if args.no_nmm else 2)
        print(f"Rate limit {args.max_rpm}/min -> {calls} calls "
              f"~= {calls / args.max_rpm:.1f} min of throttling for this condition "
              f"(plus generation time)")

    retriever = None
    if cfg.retrieval.enabled:
        retriever = ExampleRetriever(
            pool=pool,
            index_path=cfg.retrieval.index_path,
            model_name=cfg.retrieval.embedding_model,
            k=cfg.retrieval.k,
            order=cfg.retrieval.order,
            anonymize=cfg.retrieval.anonymize,
        )

    context_builder = None
    if cfg.context.enabled:
        context_builder = ParagraphContextBuffer(
            paragraphs,
            window_before=cfg.context.window_before,
            window_after=cfg.context.window_after,
            include_prior_glosses=cfg.context.include_prior_glosses,
        )

    generator = GlossGenerator(
        llm=llm,
        static_shots=pool[: cfg.static_shots] if not cfg.retrieval.enabled else None,
        retriever=retriever,
        context_builder=context_builder,
        vocab=vocab,
        glossary=glossary,
        prompt_file=cfg.gloss_prompt,
        shots_as_messages=cfg.shots_as_messages,
        shot_batch_size=cfg.shot_batch_size,
    )
    nmm = None if args.no_nmm else NMMClassifier(llm, prompt_file=cfg.nmm_prompt)

    # A cost cap on a model with no PRICING entry is worse than no cap: every call scores $0.00,
    # the guard never trips, and the run looks protected while it isn't. Refuse the combination.
    # (Unpriced runs WITHOUT a cap are still allowed -- they just warn, as before.)
    if args.max_cost_usd and not llm.spec.local and cfg.llm.model not in PRICING:
        raise SystemExit(
            f"--max-cost-usd {args.max_cost_usd} was requested, but {cfg.llm.model!r} has no "
            f"PRICING entry, so every call would record $0.00 and the cap could never trigger.\n"
            f"Add per-1M-token rates to aslgloss.llm.client.PRICING (see the Azure/OpenAI pricing "
            f"page for this deployment), or drop --max-cost-usd to run uncapped and unmetered."
        )

    budget = BudgetGuard(max_usd=args.max_cost_usd)
    budget_stopped = None

    rows, prior_glosses = [], {}
    content_filter_skipped = 0
    priced = False
    crash_error = None
    try:
        for i, ex in enumerate(test, 1):
            try:
                g = generator.generate(ex, prior_glosses=prior_glosses)
            except BadRequestError as e:
                # Azure's content filter occasionally false-positives on ordinary conversational
                # signed-narrative text (retrying identical input just reproduces the same block).
                # Skip this one sentence and keep the run rather than losing every already-billed
                # call that preceded it; the count is reported in the manifest, not silently dropped.
                if "content_filter" in str(e):
                    content_filter_skipped += 1
                    print(f"  [{i}/{len(test)}] SKIPPED (content-filter false positive on gloss): "
                          f"{ex.text[:70]!r}")
                    continue
                raise
            prior_glosses[(ex.doc_id, ex.sent_idx)] = g.gloss

            # Classification is a SEPARATE billed call from generation above; a content-filter hit
            # here must not discard the gloss result that already succeeded and was already billed
            # (was folded into the same except as generate(), so an NMM-side false positive threw
            # away a good, paid-for row and its cost along with it -- silently under-reporting spend).
            markers = {"_cost_usd": 0.0}
            if nmm is not None:
                try:
                    markers = nmm.classify(ex.text)
                except BadRequestError as e:
                    if "content_filter" in str(e):
                        content_filter_skipped += 1
                        print(f"  [{i}/{len(test)}] NMM classification skipped (content-filter "
                              f"false positive): {ex.text[:70]!r}")
                    else:
                        raise

            rows.append({
                "source": ex.text,
                "reference": ex.gloss,
                "hypothesis": g.gloss,
                "nmm": {k: v for k, v in markers.items() if not k.startswith("_")},
                "prompt_tokens": g.prompt_tokens,
                "completion_tokens": g.completion_tokens,
                "latency_s": g.latency_s,
                "cost_usd": g.cost_usd + markers["_cost_usd"],
                "n_shots": g.n_shots,
                "oov": g.oov,
                "error_tags": tag_errors(ex.text, g.gloss, ex.gloss, g.context_used, g.oov),
            })

            # Price the whole run off the first SUCCESSFUL item before committing to the rest
            # (a content-filter skip can push this past i == 1).
            if not priced:
                priced = True
                budget.add(rows[-1]["cost_usd"])
                remaining = len(test) - i
                projected = budget.project(remaining)
                print(f"  1 sentence cost ${budget.spent_usd:.4f} -> projected "
                      f"${projected:.2f} for {len(test)} (cap ${args.max_cost_usd:.2f})")
                if args.dry_run:
                    print("  --dry-run: stopping before the remaining sentences.")
                    budget_stopped = "dry_run"
                    break
                if (warning := budget.check_projection(remaining)):
                    print(f"  ABORT: {warning}")
                    budget_stopped = "projection_over_cap"
                    break
                continue

            try:
                budget.add(rows[-1]["cost_usd"])
            except BudgetExceeded as e:
                print(f"  ABORT: {e}")
                budget_stopped = "cap_exceeded"
                break

            if i % 25 == 0:
                print(f"  {i}/{len(test)}  running cost ${budget.spent_usd:.3f}")
    except Exception as e:
        # Any uncaught exception here (network timeout, a malformed LLM response, etc.) would
        # otherwise propagate out of main() and lose every already-billed sentence in `rows`,
        # since predictions.jsonl/manifest.json were only ever written after a clean loop exit --
        # undercutting BudgetGuard's own "the run stops and keeps partial results" promise for
        # every failure mode except BadRequestError. Persist what we have -- it is real, paid-for
        # work -- then re-raise so the failure is still loud.
        crash_error = f"{type(e).__name__}: {e}"
        budget_stopped = budget_stopped or f"exception: {crash_error}"
        raise
    finally:
        (out_dir / "predictions.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows)
        )
        manifest = {
            "run_id": run_id,
            "git_sha": _git_sha(),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "config": dataclasses.asdict(cfg),
            "gloss_prompt_hash": _prompt_hash(cfg.gloss_prompt),
            "nmm_prompt_hash": _prompt_hash(cfg.nmm_prompt),
            "nmm_skipped": nmm is None,
            # Non-null means the run did NOT cover the full test set — never compare a stopped
            # run's scores against a complete one.
            "budget_stopped": budget_stopped,
            "crash_error": crash_error,
            "max_cost_usd": args.max_cost_usd,
            "content_filter_skipped": content_filter_skipped,
            "n": len(rows),
            "total_cost_usd": sum(r["cost_usd"] for r in rows),
            "total_prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"\n{run_id}: {len(rows)} rows, ${manifest['total_cost_usd']:.3f} -> {out_dir}"
              + (f"  [CRASHED: {crash_error}]" if crash_error else ""))


if __name__ == "__main__":
    main()
