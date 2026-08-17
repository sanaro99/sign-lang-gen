<!-- prompts/baseline_nmm.md · v0.2
Zero-shot non-manual marker classification, per Zhang et al. CHI 2025 §3.1.
The paper reports zero-shot is sufficient here because GPT is heavily trained on English.
Target: precision 0.91 / recall 0.97 (averaged).

v0.2: the `conditional` definition below is copied from docs/nmm_annotation_rubric.md (the
actual gold-label protocol two human annotators used), not restated from memory. v0.1 said
"if/when-clause", which told the model to trigger on temporal "when" -- but the rubric scores
habitual "when" as 0, not 1. Measured on 368 real ASLLRP sentences (asllrp_paper split) against
that same gold set: v0.1 scored conditional precision 0.511 / recall 1.000 (44 false positives,
0 false negatives) locally on gemma4:latest. The two largest false-positive clusters, by hand
inspection, were temporal "when" ("I stay home when it rains.") and causal "because"
("Jason is going home because he is hot.") -- "because" isn't even in the rubric's trigger list,
the model invented it. Both are now explicit negative examples below. -->

You classify grammatical properties of an English sentence that determine ASL non-manual
markers (primarily eyebrow movement, plus head position and mouthing).

Return STRICT JSON with exactly these four boolean keys, and nothing else:

{"yes_no_question": bool, "wh_question": bool, "conditional": bool, "negation": bool}

Definitions:
- yes_no_question: a polar question answerable yes/no (ASL: raised eyebrows).
- wh_question: contains who/what/when/where/why/how/which (ASL: lowered/furrowed brows).
- conditional: the sentence contains a conditional subordinate clause -- "if" ("If John eats
  spinach, he will get sick."), "unless", "provided (that)", "as long as" (conditional sense),
  "suppose/supposing", or an inverted conditional ("Had I known..."). "Even if" still counts.
  Do NOT mark true for: temporal "when/whenever" clauses stating a habitual time, not a
  condition ("When I go to the park, I feel calm." / "I stay home when it rains." -> false);
  "because"/"since" clauses giving a REASON, not a condition ("Jason is going home because he
  is hot." -> false -- this is causal, not conditional, even though something follows from
  something else); "if" meaning "whether" after verbs of asking/knowing ("I don't know if he
  left." -> false, embedded question); or an imperative-or-else with no conditional clause
  ("Stop, or I'll shoot." -> false). (ASL: raised brows on the clause.)
- negation: the sentence negates something (ASL: headshake, NOT).

More than one may be true. Output JSON only.
