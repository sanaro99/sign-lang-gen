# Rebuilding English-to-ASL gloss translation

### What we learned from example retrieval, sentence context, and evaluation mistakes

**Sanchit, Vedant, and Raj, University of Washington Information School**
*Draft, September 2026*

## Abstract

This paper reports an independent study of the first stage of an American Sign Language generation system published at CHI 2025. That stage translates an English sentence into ASL gloss and predicts four types of non-manual information. The original code was not released, so we rebuilt the stage from the paper and recorded the parts we could not reproduce exactly.

We studied two questions. First, how does a small set of relevant English and gloss examples compare with the much larger example pool used by the original system? The CHI paper had already tested this retrieval method, so our work is a reproduction and analysis of that idea, not a new retrieval method. Second, does giving the model nearby sentences improve its gloss output? This simple context buffer did not improve our sentence-level scores. It also produced many automatic warning flags for possible context leakage, although those flags still need human review.

The project also found problems in our evaluation process. Random sentence splits can place very similar sentences in both the example pool and test set. Our first attempt to avoid that problem accidentally selected every test sentence from one signer. We fixed both problems with a stratified split by recording collection and signer. The results suggest that retrieval is useful and much cheaper in prompt tokens than showing the full pool, but the current experiment does not isolate retrieval from the number of examples. The evidence about sentence context is also incomplete. We generated outputs for a discourse-focused probe, but the planned blind human coding and scoring have not been completed.

## 1. Where the project came from

This project began in the spring during an Implementing and Managing GenAI course. The first prototype was meant to add a sign language overlay to YouTube and other video platforms. It downloaded a transcript, looked up one ASL sign video for each English word, and joined the clips with FFmpeg. That prototype was enough to show the idea, but it was not a translation system. ASL grammar, facial information, spatial reference, and sentence meaning cannot be handled by replacing English words one at a time.

During the summer, we continued the work as an independent study with faculty guidance. Professor Richard Ladner shared the CHI 2025 paper *Towards AI-driven Sign Language Generation with Non-manual Markers* by Zhang and colleagues. The paper gave us a concrete system to study and a much better account of the problem than our first prototype.

Zhang et al. built a three-stage system. The first stage translates English into ASL gloss and predicts non-manual information. The second stage turns those representations into body poses. The third stage renders a video of a signer. The authors evaluated the full system with 30 Deaf and hard-of-hearing signers. We worked only on the first stage. Our project does not generate or evaluate signing video.

ASL gloss is a written label sequence used to describe signs. It is useful for annotation and for connecting parts of a software pipeline, but it is not ASL itself. Gloss can leave out facial grammar, body movement, where signs occur in space, and how the two hands move separately. Our scores therefore measure agreement with reference annotations, not whether a Deaf viewer would accept or understand a generated video.

## 2. Questions we studied

The CHI system translated one sentence at a time. We wanted to know whether neighboring sentences could help with pronouns, topic continuity, and other meanings that are unclear in isolation.

We also wanted to reduce the size of the example prompt. The CHI system used about 1,474 to 1,494 English and gloss pairs in its main configuration. The paper used a multi-prompting method to send those examples to GPT-4o. In Appendix B.4, the same paper tested retrieval: it anonymized names, embedded the English sentences, and selected the 50, 100, or 200 most similar examples for each input. Its best reported retrieval setting used 50 anonymized examples. We followed that idea and tested it on our reconstructed dataset and split.

Our questions were:

1. How do static examples, retrieved examples, and the full example pool compare on our data?
2. Does a simple neighboring-sentence prompt change gloss quality?
3. How much prompt text and money does each setting use?
4. What evaluation mistakes can produce believable but incorrect results?

The original CHI paper did not use neighboring sentences, but the general idea of discourse context was already present in sign language research. Sincan et al. studied context for sign-to-text translation in 2023. Tanzer et al. showed in 2024 that sentence-level clips often leave out information that Deaf annotators need. Jang et al. used previous translations and other context for sign-to-text translation in 2025.

After our August draft was finished, Baltatzis and colleagues released *DiscoSign* on September 2, 2026. DiscoSign addresses the same English-to-ASL-gloss direction. It keeps earlier sentence and gloss pairs, tracks spatial references and concept choices, and evaluates discourse-specific behavior. Our context buffer was developed before that paper became public, but it is no longer accurate to describe discourse-aware text-to-gloss translation as new. Our experiment is narrower: it tests a simple context prompt, its interaction with retrieval, and possible leakage into the target output.

## 3. What we built

The software has separate switches for example retrieval and sentence context. This produced four main conditions:

| Condition | Examples | Context |
|---|---:|---|
| Static baseline | 8 fixed examples | No |
| Context only | 8 fixed examples | Yes |
| Retrieval | 50 retrieved examples | No |
| Retrieval and context | 50 retrieved examples | Yes |

These four conditions use `gpt-5.4-mini`. The endpoint did not honor temperature zero, so the outputs were not deterministic. We ran each condition twice. The main tables below show the later completed run. We discuss this reporting choice as a limitation because two runs are not enough to estimate model-level variation.

### 3.1 Translation and non-manual information

The translation prompt contains instructions about our gloss format, a set of English and gloss examples, and the target English sentence. The non-manual classifier is a separate zero-shot call. It predicts whether the sentence contains a yes or no question, a wh-question, a conditional, or negation.

Our implementation follows the published architecture, but it is not an exact reproduction of the CHI system. We could not use the same GPT-4o snapshot, the same processed set of 1,843 pairs, the authors' exact prompts, or their 3,915-entry dictionary constraint. The eight-example baseline is an ablation anchor for our experiment. It should not be treated as the CHI system.

We also ran a best-effort full-pool reconstruction with 1,249 examples and `gemma4`. Because this row uses a different model, we do not compare its absolute score directly with the four hosted conditions.

### 3.2 Retrieval

We encoded each English sentence in the example pool with `all-MiniLM-L6-v2` and stored the vectors in a FAISS index. For each test sentence, the system retrieved the nearest examples by cosine similarity. Following Zhang et al., the default setting replaced personal names with pronouns during retrieval and used 50 examples.

The main retrieval comparison has an important confound. It compares 8 static examples with 50 retrieved examples, so it changes both the selection method and the number of examples. We also ran retrieval with 8 examples, which gives a closer matched-count comparison, but that condition had one completed run rather than the two runs used for the main four-condition set.

### 3.3 Neighboring-sentence context

The context prompt shows the two previous utterances and one following utterance from the same ASLLRP recording collection. It also includes the system's earlier glosses when they are available. The prompt marks the current sentence as the target and asks the model to translate only that sentence.

We call this neighboring-utterance context because a recording collection is not always the same thing as a written paragraph. The use of a following sentence also assumes an offline use case where the full transcript is available. A live overlay could use only earlier sentences.

## 4. Data and evaluation

We used ASLLRP, the same source family used by Zhang et al. The references are human linguistic annotations of ASL videos. They should not be described as glosses written by Deaf signers because the people who signed the videos and the people who annotated them are not necessarily the same.

Our final split contains 643 test sentences from 15 recording collections and four signers. The example pool contains 1,249 pairs. We held out whole collections and sampled collections from each signer so that the test set would not come from only one person.

### 4.1 Two split problems

The first problem was near-duplicate leakage. ASLLRP contains repeated or paraphrased material across recordings. In one simulated random split of our 2,286-pair subset, 23.2 percent of test sentences had a pool sentence above our cosine-similarity threshold of 0.9. A nearest-neighbor system that simply copied the gloss of the closest pool sentence scored 0.074 BLEU-4 on that random split. On an earlier single-signer collection-held-out split, it scored 0.002. In the final stratified split used for our main results, the copier floor was 0.037.

This does not prove that Zhang et al.'s exact split had 23.2 percent leakage. We do not have their processed data or split. It shows that the random sentence split described in their paper is exposed to this problem on a related reconstruction.

Our first collection-level split created a different problem. Its fixed ordering placed every test item under one signer. That was a bug in our splitting procedure, not a property of ASLLRP. We replaced it with signer-stratified collection sampling and added checks for signer coverage.

### 4.2 Scores

We report several measures because each leaves something out.

BLEU-4 compares matching sequences of one to four tokens across the corpus. It is common in machine translation, but it is noisy for short gloss sequences. We use paired bootstrap resampling for BLEU-4 comparisons.

Sign-selection F1 compares the lexical cores of the predicted and reference gloss tokens. It ignores order and much of ASLLRP's annotation detail. It is easier to interpret as a vocabulary-selection score, but a high value does not mean that the sequence is good ASL. We use paired tests on per-sentence F1 differences.

chrF measures character overlap. We also report prompt tokens and estimated API cost. The copy-only nearest-neighbor system is included as a floor because a retrieval system should do more than copy a similar training example.

### 4.3 Statistical history

We wrote a confirmatory plan before the final experiments, but the run did not follow that plan cleanly. The plan set a smallest effect of interest of 0.01 for sign-selection F1 and required one model for all conditions. Early runs mixed models, which invalidated that comparison family. We later completed a single-model four-condition set after seeing the earlier results. BLEU-4 was also restored as a main measure after exploratory work.

For those reasons, we do not describe the final tables as a fully preregistered confirmatory test. They are a structured follow-up on a fixed split. Confidence intervals show the uncertainty from resampling sentences within a run. They do not include a reliable estimate of model-to-model or run-to-run variation. We also planned equivalence tests for sign-selection F1, but we did not complete them.

## 5. Results

Table 1 reports the later completed run for each main condition. The retrieval and context condition contains 642 outputs because one sentence was skipped. The other hosted conditions contain 643.

| Condition | Model | n | BLEU-4 | chrF | Sign-F1 | Average prompt tokens | Run cost |
|---|---|---:|---:|---:|---:|---:|---:|
| Copy-only floor | None | 643 | 0.037 | 0.275 | 0.361 | n/a | n/a |
| Static baseline, 8 examples | gpt-5.4-mini | 643 | 0.043 | 0.301 | 0.543 | 1,236 | $0.74 |
| Context only, 8 examples | gpt-5.4-mini | 643 | 0.033 | 0.292 | 0.547 | 1,268 | $0.74 |
| Retrieval, 50 examples | gpt-5.4-mini | 643 | 0.128 | 0.426 | 0.667 | 3,047 | $1.33 |
| Retrieval and context, 50 examples | gpt-5.4-mini | 642 | 0.131 | 0.427 | 0.664 | 3,087 | $1.34 |
| Full pool, 1,249 examples | gemma4 | 643 | 0.114 | 0.428 | 0.627 | 65,870 | Local run |

### 5.1 Retrieved examples

The 50-example retrieval condition scored much higher than the 8-example static baseline. Sign-selection F1 increased by 0.124, with a 95 percent confidence interval from 0.110 to 0.138. BLEU-4 increased from 0.043 to 0.128. The same pattern appeared when context was turned on.

These numbers show that the full retrieval setting worked better than our small static baseline. They do not show that retrieval alone caused the entire difference because the retrieval condition also had 42 more examples. The matched-count retrieval run helps with this question: at `k=8`, retrieval reached 0.101 BLEU-4 and 0.641 sign-F1, compared with 0.043 and 0.543 for the static baseline. We treat this as supporting evidence rather than a final estimate because the `k=8` condition was run once and needs a second run and direct paired analysis.

Retrieval used about 3,047 prompt tokens per sentence, compared with 65,870 for the full-pool reconstruction. The models differ, so their quality scores and dollar costs are not directly comparable. The token counts still show the size of the prompt reduction.

Increasing retrieval from 8 to 25 and then 50 examples improved both BLEU-4 and sign-selection F1 in the runs we completed. At 100 examples, BLEU-4 increased again to 0.133 while sign-selection F1 stayed almost flat at 0.667. In this experiment, 50 examples was a reasonable cost choice, not a proven optimum.

### 5.2 Neighboring utterances

The context buffer did not produce a clear sign-selection F1 change. Without retrieval, the estimated change was 0.003, with a 95 percent confidence interval from -0.006 to 0.012. With retrieval, the estimated change was -0.003, with an interval from -0.011 to 0.004. BLEU-4 moved down in the first comparison and slightly up in the second.

We also changed the context window. Sign-selection F1 stayed close to the no-context baseline at all three sizes. An automatic leakage warning increased from 20.5 percent to 33.7 percent and then 41.8 percent as the window grew. This warning is only a token-overlap heuristic. It has not been checked by two human coders, so it is not an estimate of the true leakage rate.

The result is limited to this prompt, split, and evaluation. It does not show that discourse context is useless. Our standard test set was not designed around sentences that require context, and our metrics do not measure consistent spatial reference or concept choice across a passage. We generated outputs for a discourse-focused probe, but its planned blind human coding and scoring have not been completed.

### 5.3 Non-manual classification

We scored the zero-shot non-manual classifier on 399 completed items from a 400-item label-enriched sample. We used lexical cues to enrich the sample so that rare marker types would be represented. Two annotators then labeled the sample and resolved disagreements. Its precision values should not be read as corpus-wide performance.

| Marker | Precision | Recall | F1 | Gold positives |
|---|---:|---:|---:|---:|
| Yes or no question | 0.983 | 0.983 | 0.983 | 58 |
| Wh-question | 0.706 | 1.000 | 0.828 | 36 |
| Conditional | 0.986 | 0.883 | 0.932 | 77 |
| Negation | 0.971 | 0.990 | 0.980 | 100 |

The macro precision and recall were close to the 0.91 and 0.97 reported by Zhang et al., but the samples, model, prompts, and labels differ. We therefore treat the comparison as a rough check, not a reproduction of their NMM result. Wh-question precision was the weakest value because embedded clauses such as "he asked what she wanted" were sometimes marked as questions.

### 5.4 Diagnostic evidence about retrieval

For each sentence, we measured the fraction of its unique reference gloss labels that appeared in the retrieved examples, then averaged that fraction across the test set. Across the four retrieval sizes, this coverage measure was strongly associated with BLEU-4. A linear fit over those four aggregate points had an R-squared value of 0.989. The whole pool had 89.7 percent coverage under this definition, while 100 retrieved examples had 82.6 percent coverage.

This is evidence for a vocabulary-coverage explanation, but it is not a hard ceiling on retrieval. Four aggregate points are too few to prove a causal mechanism, and the linear relationship may not continue outside the observed range. A retriever could also help by finding better structural examples, not only by adding vocabulary. Changing the order of the same 50 retrieved examples did not produce a clear score change, which is consistent with the coverage explanation but does not prove it.

Our automatic OOV flag also became less common under retrieval. That result needs careful wording because the flag is based on the pool vocabulary and does not count every fingerspelled `fs-*` form as OOV. We report it as a software diagnostic, not a human-coded translation error.

We also tested a greedy set-cover selector with eight examples. It scored 0.109 BLEU-4, compared with 0.101 for ordinary retrieval. The estimated difference was 0.0084, with a 95 percent confidence interval from -0.0002 to 0.0179 and p = 0.062. Because the interval crossed zero, we count this as a null result.

Turning off name anonymization changed sign-selection F1 from 0.6674 to 0.6638. The estimated difference was -0.0036, with a 95 percent confidence interval from -0.0105 to 0.0032 and p = 0.29. BLEU-4 changed only slightly, from 0.1278 to 0.1288. We found no clear effect from this ablation.

## 6. What we learned

Most of our problems came from evaluation. One aggregation script selected the wrong run, and our first comparison mixed models. Both errors produced plausible tables, so we now check run IDs and model names before comparing results. Future run manifests should also record split hashes and metric versions.

The retrieval result is useful, even with the current confound. Relevant examples produced better outputs than our small fixed set, and they used far fewer prompt tokens than the full pool. A second matched-count run and direct paired analysis should be the next step if we want a cleaner estimate of the selection effect.

The context experiment exposed another limitation. Giving a model more text is not the same as modeling discourse. The prompt asked the model to use neighboring sentences without translating them, but our standard metrics offered little information about whether it handled reference or topic continuity correctly. DiscoSign stores discourse state and uses measures designed for those decisions. In our setup, a plain context window was not enough.

## 7. Limitations

This study uses one corpus and one main split. The split includes four signers but does not test generalization to unseen signers. Our exact processed subset differs from the one used by Zhang et al.

The four main conditions use a model that samples at inference time. Two runs per condition show that the large retrieval difference was bigger than the observed run-to-run movement, but two runs do not measure the full variance. The reported confidence intervals mostly describe sentence sampling within one run.

The main retrieval comparison is not matched for shot count. The full-pool comparison uses another model. Both facts limit causal claims.

The context test does not focus on cases that need discourse information. Its leakage and pronoun tags are automatic triage rules that still require human checking. We generated the discourse-probe outputs, but we have not completed the planned blind human coding, scoring, or Deaf-community review.

Gloss is a limited representation of ASL, and none of our experiments evaluates generated signing with Deaf viewers. We cannot claim that a score increase makes an ASL overlay understandable, natural, or acceptable.

## 8. Conclusion

We rebuilt the text-to-gloss and non-manual classification stage described by Zhang et al. and documented where our implementation differs from theirs. Retrieval used about 95 percent fewer prompt tokens than the full-pool reconstruction and outperformed the eight-example baseline. Because the full-pool run used another model, we cannot tell whether retrieval preserved full-pool quality. The matched-count result points in the same direction, but it needs a second run and direct paired analysis.

Our simple neighboring-utterance prompt did not improve sentence-level BLEU-4 or sign-selection F1 in a stable way. That finding applies to this prompt and test set. It does not settle the broader question of discourse-aware translation. Recent DiscoSign results and our unfinished human evaluation show why discourse needs its own examples and measures.

Our mistakes are part of the result. Random sentence splitting exposed the test set to near duplicates. Our first repair created a single-signer test set. Later, model mismatches and result aggregation caused more confusion. Future evaluations can check for these specific failures before trusting a score.

## References

Baltatzis, V., Inan, M., Gillis, C., Kushalnagar, R., Quandt, L. C., Findlater, L., and Lea, C. (2026). [DiscoSign: Discourse-aware text to sign language gloss translation](https://arxiv.org/abs/2609.02796). Accepted at EMNLP 2026.

Jang, Y., Raajesh, H., Momeni, L., Varol, G., and Zisserman, A. (2025). [Lost in translation, found in context: Sign language translation with contextual cues](https://openaccess.thecvf.com/content/CVPR2025/html/Jang_Lost_in_Translation_Found_in_Context_Sign_Language_Translation_with_CVPR_2025_paper.html). CVPR 2025.

Muller, M., Jiang, Z., Moryossef, A., Rios, A., and Ebling, S. (2023). [Considerations for meaningful sign language machine translation based on glosses](https://aclanthology.org/2023.acl-short.60/). ACL 2023.

Neidle, C., Opoku, A., and Metaxas, D. (2022). [ASL video corpora and Sign Bank: Resources available through the American Sign Language Linguistic Research Project](https://arxiv.org/abs/2201.07899).

Sincan, O. M., Camgoz, N. C., and Bowden, R. (2023). [Is context all you need? Scaling neural sign language translation to large domains of discourse](https://openaccess.thecvf.com/content/ICCV2023W/ACVR/papers/Sincan_Is_Context_all_you_Need_Scaling_Neural_Sign_Language_Translation_ICCVW_2023_paper.pdf). ICCV Workshops 2023.

Tanzer, G., Shengelia, M., Harrenstien, K., and Uthus, D. (2024). [Reconsidering sentence-level sign language translation](https://aclanthology.org/2024.emnlp-main.360/). EMNLP 2024.

Yin, K., Moryossef, A., Hochgesang, J., Goldberg, Y., and Alikhani, M. (2021). [Including signed languages in natural language processing](https://aclanthology.org/2021.acl-long.570/). ACL 2021.

Zhang, H., Shalev-Arkushin, R., Baltatzis, V., Gillis, C., Laput, G., Kushalnagar, R., Quandt, L. C., Findlater, L., Bedri, A., and Lea, C. (2025). [Towards AI-driven sign language generation with non-manual markers](https://doi.org/10.1145/3706598.3713855). CHI 2025.
