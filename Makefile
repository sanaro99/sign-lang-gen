.PHONY: setup data index baseline rag all-conditions asllrp-data asllrp-index asllrp-dictionary asllrp-dict-run asllrp-dict-matrix asllrp-conditions signbank-translations asllrp-translations-dictionary asllrp-translations-ablation eval test lint clean

setup:
	pip install -r requirements.txt && pip install -e .

data:
	python scripts/download_data.py --dataset aslg_pc12

index:
	python scripts/build_index.py --config configs/context_plus_rag.yaml

baseline:
	python scripts/run_experiment.py --config configs/baseline.yaml

rag:
	python scripts/run_experiment.py --config configs/rag_only.yaml

all-conditions:
	python scripts/run_experiment.py --config configs/baseline.yaml
	python scripts/run_experiment.py --config configs/rag_only.yaml
	python scripts/run_experiment.py --config configs/context_only.yaml
	python scripts/run_experiment.py --config configs/context_plus_rag.yaml

# Real-ASL (ASLLRP) track — needs DAI collection zips in gitignored data/dai/ first.
asllrp-data:
	python scripts/download_data.py --dataset asllrp

asllrp-index:
	python scripts/build_index.py --config configs/asllrp_rag.yaml

# Merges the pool-derived map with the ASLLRP Sign Bank labels (ASLLVD + RIT CSVs in
# gitignored data/signbank/), plus a deranged placebo control. Use --source signbank instead of
# merged for the Sign Bank alone, or omit --source entirely for the pool-only approximation.
asllrp-dictionary:
	python scripts/build_gloss_dictionary.py --data-dir data/processed/asllrp --source merged --emit-placebo

asllrp-dict-run:
	python scripts/run_experiment.py --config configs/asllrp_dict.yaml --no-nmm

# The Sign Bank's "Related English Words" field — the English column absent from every CSV export.
# Harvests ~6,600 pages from the DAI sequentially (~1 hour, read-only, no login). Output is
# gitignored: ASLLRP redistribution is prohibited. See docs/signbank_translations.md.
signbank-translations:
	python scripts/harvest_signbank_translations.py --collect --variants variants.json
	python scripts/harvest_signbank_translations.py --variants variants.json --out translations.jsonl
	python scripts/build_signbank_translations.py --harvest translations.jsonl

# Does that field actually buy anything? One-variable ablation against asllrp_dict, plus the
# placebo that separates lexical signal from prompt bulk. Build the dictionary first.
asllrp-translations-dictionary:
	python scripts/build_gloss_dictionary.py --data-dir data/processed/asllrp --source merged_translations --emit-placebo

asllrp-translations-ablation:
	python scripts/run_experiment.py --config configs/asllrp_dict_translations.yaml --no-nmm
	python scripts/run_experiment.py --config configs/asllrp_dict_translations_placebo.yaml --no-nmm

# The dictionary matrix: three arms crossed with the dictionary, plus the placebo control.
# Compare all four against asllrp_dict (NOT asllrp_baseline) -- pre-registered family of 4,
# Bonferroni threshold 0.0125. See docs/decision_log.md 2026-07-25.
# Run asllrp-dictionary first: dict-matrix needs gloss_dictionary_placebo.json.
asllrp-dict-matrix:
	python scripts/run_experiment.py --config configs/asllrp_dict_placebo.yaml --no-nmm
	python scripts/run_experiment.py --config configs/asllrp_dict_rag.yaml --no-nmm
	python scripts/run_experiment.py --config configs/asllrp_dict_context.yaml --no-nmm
	python scripts/run_experiment.py --config configs/asllrp_dict_context_rag.yaml --no-nmm

asllrp-conditions:
	python scripts/run_experiment.py --config configs/asllrp_baseline.yaml --no-nmm
	python scripts/run_experiment.py --config configs/asllrp_rag.yaml --no-nmm
	python scripts/run_experiment.py --config configs/asllrp_context.yaml --no-nmm
	python scripts/run_experiment.py --config configs/asllrp_context_rag.yaml --no-nmm

eval:
	python scripts/evaluate.py --results-dir results/ --out results/summary.csv

# The team's MARCH 2026 prototype method (asl-gen @ 10d58ba), run on an illustrative set of test
# sentences for the three-way technique comparison. Nothing is scored, so --n is a readability
# choice, not a sample size. Uncapped: gpt-5-mini has no PRICING entry.
poc:
	python scripts/run_poc_march.py --n 24

# Rebuild the standalone comparison page (docs/showcase.html) from whatever runs exist.
# Add POC_RUN=results/poc_march_gpt-5-mini_<ts> once `make poc` has been run to include the
# prototype's row; without it the page renders complete and says which row is missing.
showcase:
	python scripts/build_showcase.py $(if $(POC_RUN),--poc-run $(POC_RUN))

test:
	pytest -q

lint:
	ruff check src/ scripts/ tests/

clean:
	rm -rf data/interim/* data/processed/*
