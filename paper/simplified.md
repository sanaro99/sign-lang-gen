# Retrieval and sentence context for turning English into ASL gloss

### A close reproduction of one stage of a sign language generation system

**Sanchit, Vedant, and Raj, University of Washington Information School**
*Draft, September 2026*

## Abstract

This paper reports our attempt to reproduce the first stage of an American Sign Language generation system published at CHI 2025. That stage translates an English sentence into ASL gloss and predicts four types of non-manual information. We reproduced the published system as closely as we could, but an exact reproduction was not possible. The authors did not release their code or full prompts, the GPT-4o snapshot used in the paper had been retired from the API available to us, and we could not reconstruct the exact training and test split from the paper.

We studied two changes to the reproduced system. The first retrieves English and gloss examples that are similar to the sentence being translated. The CHI paper had already tested this method, so we treat our experiment as a reproduction and further analysis of their idea. The second gives the model nearby sentences. We only completed an initial study of sentence context, so we do not draw a general conclusion about whether context helps ASL translation.

Retrieval used far fewer prompt tokens than the full example pool and performed better than our eight-example baseline. Our main comparison changes both the example-selection method and the number of examples, so it does not measure the effect of retrieval alone. We also found that data preparation matters as much as the model choice. ASLLRP contains repeated material, multiple signers, detailed transcription conventions, and recording collections that should remain together when data is split. These properties affect both the test set and the scores.

## 1. Introduction

Zhang et al. built a three-stage sign language generation system. The first stage translates English into ASL gloss and predicts non-manual information. The second stage turns those representations into body poses. The third stage renders a video of a signer. The authors evaluated the full system with 30 Deaf and hard-of-hearing signers. We worked only on the first stage. Our project does not generate or evaluate signing video.

ASL gloss is a written label sequence used to describe signs. It is useful for annotation and for connecting parts of a software pipeline, but it is not ASL itself. Gloss can leave out facial grammar, body movement, where signs occur in space, and how the two hands move separately. Our scores therefore measure agreement with reference annotations, not whether a Deaf viewer would accept or understand a generated video.

## 2. Questions we studied

The CHI system translated one sentence at a time. We wanted to know whether neighboring sentences could help with pronouns, topic continuity, and other meanings that are unclear in isolation.

We also wanted to reduce the size of the example prompt. The CHI system used about 1,474 to 1,494 English and gloss pairs in its main configuration. The paper used a multi-prompting method to send those examples to GPT-4o. In Appendix B.4, the same paper tested retrieval: it anonymized names, embedded the English sentences, and selected the 50, 100, or 200 most similar examples for each input. Its best reported retrieval setting used 50 anonymized examples. We followed that idea and tested it on our reconstructed dataset and split.

Our questions were:

1. How do static examples, retrieved examples, and the full example pool compare on our data?
2. Does a simple neighboring-sentence prompt change gloss quality?
3. How much prompt text and money does each setting use?
4. How do the dataset split and gloss-normalization choices affect the scores?

The original CHI paper did not use neighboring sentences, but the importance of context was already discussed in sign language research. Sincan et al. studied context for sign-to-text translation in 2023. Tanzer et al. showed in 2024 that isolated sentence clips may leave out information needed for interpretation. Jang et al. used previous translations and other context for sign-to-text translation in 2025. Our experiment asks a narrower question: what happens when nearby utterances are added to the prompt of the reproduced text-to-gloss system?

## 3. What we built

The software has separate switches for example retrieval and sentence context. This produced four main conditions:

| Condition | Examples | Context |
|---|---:|---|
| Static baseline | 8 fixed examples | No |
| Context only | 8 fixed examples | Yes |
| Retrieval | 50 retrieved examples | No |
| Retrieval and context | 50 retrieved examples | Yes |

These four conditions use `gpt-5.4-mini`. The endpoint did not honor temperature zero, so the outputs were not deterministic. We ran each condition twice. The main tables below show the later completed run. We discuss this reporting choice as a limitation because two runs are not enough to estimate model-level variation.

### 3.1 Baseline reproduction

The translation prompt contains instructions about the gloss format, a set of English and gloss examples, and the target English sentence. We also reproduced the paper's separate zero-shot call for four non-manual labels: yes or no question, wh-question, conditional, and negation. We kept that part of the system for fidelity, but it was not a main focus of our work.

Our implementation is the closest reproduction we could make from the published description. It follows the same stage structure, the same general prompting setup, the same ASLLRP source, and the same zero-shot treatment of the non-manual labels. It is not exact. The authors did not release their code or full prompts. The `gpt-4o-2024-05-13` snapshot had been retired from the API that served it by the time we completed these runs. We also did not have their processed set of 1,843 pairs or their 3,915-entry dictionary constraint. The paper describes a random split, but it does not provide the exact item membership or seed needed to recreate that split.

The eight-example baseline is the control condition for our four-condition ablation. It is not, by itself, the complete reference system. We also ran a full-pool reconstruction with 1,249 examples and `gemma4`. That run is closer to the reference system's example count, but it uses a different model and lacks the original dictionary constraint. We use it to study prompt size, not to claim an exact numerical reproduction of the CHI result.

### 3.2 Retrieval

We encoded each English sentence in the example pool with `all-MiniLM-L6-v2` and stored the vectors in a FAISS index. For each test sentence, the system retrieved the nearest examples by cosine similarity. Following Zhang et al., the default setting replaced personal names with pronouns during retrieval and used 50 examples.

The main retrieval comparison has an important confound. It compares 8 static examples with 50 retrieved examples, so it changes both the selection method and the number of examples. We also ran retrieval with 8 examples, which gives a closer matched-count comparison, but that condition had one completed run rather than the two runs used for the main four-condition set.

### 3.3 Neighboring-sentence context

The context prompt shows the two previous utterances and one following utterance from the same ASLLRP recording collection. It also includes the system's earlier glosses when they are available. The prompt marks the current sentence as the target and asks the model to translate only that sentence.

We call this neighboring-utterance context because a recording collection is not always the same thing as a written paragraph. The use of a following sentence also assumes an offline use case where the full transcript is available. A live overlay could use only earlier sentences.

## 4. Data and evaluation

We used ASLLRP, the same source family used by Zhang et al. The references are human linguistic annotations of ASL videos. ASLLRP is an important linguistic resource, but it is difficult to turn into a clean English-to-gloss benchmark. It contains repeated or closely related material across recordings, several levels of annotation detail, and citation forms that may differ even when the underlying sign is similar.

Our final split contains 643 test sentences from 15 recording collections and four signers. The example pool contains 1,249 pairs. We held out whole recording collections, then sampled collections across signers so that the test set would not come from only one person. This stratification does not make the dataset perfect, but it gives a more useful test than a split that mixes near-duplicate sentences or holds out only one signer.

### 4.1 Building the ASLLRP split

The first problem was near-duplicate leakage. ASLLRP contains repeated or paraphrased material across recordings. In one simulated random split of our 2,286-pair subset, 23.2 percent of test sentences had a pool sentence above our cosine-similarity threshold of 0.9. A nearest-neighbor system that simply copied the gloss of the closest pool sentence scored 0.074 BLEU-4 on that random split. On an earlier single-signer collection-held-out split, it scored 0.002. In the final stratified split used for our main results, the copier floor was 0.037.

This does not prove that Zhang et al.'s exact split had 23.2 percent leakage. We do not have their processed data or split. It shows that the random sentence split described in their paper is exposed to this problem on a related reconstruction.

An early collection-level split placed every test item under one signer because it walked through the collections in a fixed order. We replaced it with signer-stratified collection sampling and added checks for signer coverage. This was one reason we came to see stratification as part of the dataset design rather than a minor implementation choice.

### 4.2 Scores

We report several measures because each leaves something out.

BLEU-4 compares matching sequences of one to four tokens across the corpus. It is a reasonable translation metric, but it rewards exact local ordering and is noisy for short gloss sequences. ASL gloss order can differ from English order, and more than one gloss sequence may express a similar meaning. At the same time, order is not irrelevant. Topic placement, predicate structure, negation, and reference can change the meaning or grammatical quality of a sequence. We use paired bootstrap resampling for BLEU-4 comparisons.

We built sign-selection F1 to answer a simpler question: did the system choose the right signs? It compares the lexical cores of the predicted and reference gloss tokens while ignoring order and much of ASLLRP's transcription detail. This makes it less sensitive to surface notation than BLEU-4, but a high Sign-F1 does not mean that the sequence is grammatical ASL. We use paired tests on per-sentence F1 differences.

chrF measures character overlap. We also report prompt tokens and estimated API cost. The copy-only nearest-neighbor system is included as a floor because a retrieval system should do more than copy a similar training example. BLEU-4 and Sign-F1 are best read together: one is strict about local sequence overlap, while the other deliberately ignores sequence.

### 4.3 Statistical comparisons

We compare conditions on the same test sentences. Sign-F1 is computed per sentence, so we test paired sentence-level differences. BLEU-4 is computed over the corpus, so we use paired bootstrap resampling. The confidence intervals describe variation across the test sentences in a run. They do not measure every source of variation between models or repeated API calls.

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

### 5.2 Initial sentence-context experiment

In the runs we completed, the context buffer did not produce a clear Sign-F1 change. Without retrieval, the estimated change was 0.003, with a 95 percent confidence interval from -0.006 to 0.012. With retrieval, the estimated change was -0.003, with an interval from -0.011 to 0.004. BLEU-4 moved down in the first comparison and slightly up in the second.

We also tried three context-window sizes. Sign-F1 stayed close to the no-context baseline. A simple token-overlap check fired more often as the window grew, which suggested that some outputs may have copied material from nearby sentences. This was a diagnostic rule, not a direct measure of translation quality.

We did not spend enough time on the context experiment to treat it as a settled result. The standard test set was not designed around sentences that require context, and neither BLEU-4 nor Sign-F1 measures whether a system keeps a person, location, or topic consistent across several sentences. A stronger study would begin with examples where the correct gloss actually depends on nearby utterances and would evaluate those decisions directly.

### 5.3 Non-manual labels

We reproduced the paper's zero-shot classifier for four non-manual labels and checked 399 outputs from a 400-item enriched sample. Its macro precision and recall were close to the values reported by Zhang et al. This part of the project mostly followed their method, and we did not study it further. It is included as a check that this part of the reproduced pipeline behaved in roughly the expected way.

### 5.4 What retrieval appears to supply

For each sentence, we measured the fraction of its unique reference gloss labels that appeared in the retrieved examples, then averaged that fraction across the test set. Across the four retrieval sizes, this coverage measure was strongly associated with BLEU-4. A linear fit over those four aggregate points had an R-squared value of 0.989. The whole pool had 89.7 percent coverage under this definition, while 100 retrieved examples had 82.6 percent coverage.

This is evidence for a vocabulary-coverage explanation, but it is not a hard ceiling on retrieval. Four aggregate points are too few to prove a causal mechanism, and the linear relationship may not continue outside the observed range. A retriever could also help by finding better structural examples, not only by adding vocabulary. Changing the order of the same 50 retrieved examples did not produce a clear score change, which is consistent with the coverage explanation but does not prove it.

Our automatic OOV flag also became less common under retrieval. That result needs careful wording because the flag is based on the pool vocabulary and does not count every fingerspelled `fs-*` form as OOV. We report it as a software diagnostic, not a human-coded translation error.

We also tested a greedy set-cover selector with eight examples. It scored 0.109 BLEU-4, compared with 0.101 for ordinary retrieval. The estimated difference was 0.0084, with a 95 percent confidence interval from -0.0002 to 0.0179 and p = 0.062. Because the interval crossed zero, we count this as a null result.

Turning off name anonymization changed sign-selection F1 from 0.6674 to 0.6638. The estimated difference was -0.0036, with a 95 percent confidence interval from -0.0105 to 0.0032 and p = 0.29. BLEU-4 changed only slightly, from 0.1278 to 0.1288. We found no clear effect from this ablation.

## 6. What we learned

The hardest part of reproducing the first stage was deciding what counted as the same experiment. The original GPT-4o snapshot was no longer available, the code and complete prompts were not public, and the exact split could not be reconstructed. Our system follows the published architecture as closely as possible, but its scores should be read as results from our reconstruction rather than as a direct rerun of the CHI system.

ASLLRP was built as a linguistic corpus, not as a ready-made machine translation benchmark. Its repeated material, recording structure, signer distribution, and detailed gloss notation all affect the result. Holding out whole collections and stratifying across signers reduced two obvious problems. A purpose-built benchmark would have a fixed public split, consistent sentence alignment, signer information, document boundaries, and clear rules for normalizing gloss forms.

BLEU-4 was still useful, especially for checking whether longer parts of a predicted sequence matched the reference. It was not enough by itself. Our Sign-F1 metric was useful because it separated sign choice from exact transcription and order. It also has an obvious weakness: it treats two sequences with the same signs as equal even when one has a poor structure.

A better version of Sign-F1 could keep its lexical matching and add limited credit for structure. It could check whether a topic or referent appears in an acceptable part of the sequence, whether the predicate and its arguments stay together, and whether negation or question information is attached to the right clause. It should allow more than one valid ordering instead of assuming that every sentence has one fixed subject-first or verb-last form. Building that metric would require ASL expertise and references that include acceptable alternatives.

Retrieval remains useful as an efficiency result. Relevant examples performed better than our small fixed set and used much less prompt text than the full pool. The sentence-context work is less complete. The initial runs tell us that simply adding nearby utterances did not move our current metrics much, but they do not tell us whether a better context method would help.

## 7. Scope and next steps

This study uses one reconstructed ASLLRP subset and one main split. The main retrieval comparison also changes the number of examples from 8 to 50, and the full-pool run uses another model. A matched static and retrieved comparison at the same example counts would give a cleaner result.

Gloss is a limited representation of ASL, and our work covers only the English-to-gloss stage. A cleaner public benchmark would make later reproduction work easier. Sign-F1 also needs carefully chosen structure checks. Sentence context should be tested on examples where the neighboring utterances can change the correct translation.

## 8. Conclusion

We reproduced the text-to-gloss stage described by Zhang et al. as closely as the available model, data, and paper description allowed. We also reproduced their retrieval approach and measured it on our own stratified ASLLRP split. Retrieval used about 95 percent fewer prompt tokens than the full-pool reconstruction and performed better than the eight-example baseline. Because the main comparison changes the example count and the full-pool run uses another model, we do not claim that retrieval alone caused the entire difference.

The project left us with two practical conclusions about data and measurement. English-to-ASL-gloss systems need splits that account for recording collections and signer distribution. Their metrics also need to distinguish choosing the right signs from arranging them into a plausible gloss sequence. BLEU-4 and Sign-F1 each capture one part of that problem. Later work should combine lexical accuracy with a flexible measure of ASL structure.

## References

Jang, Y., Raajesh, H., Momeni, L., Varol, G., and Zisserman, A. (2025). [Lost in translation, found in context: Sign language translation with contextual cues](https://openaccess.thecvf.com/content/CVPR2025/html/Jang_Lost_in_Translation_Found_in_Context_Sign_Language_Translation_with_CVPR_2025_paper.html). CVPR 2025.

Muller, M., Jiang, Z., Moryossef, A., Rios, A., and Ebling, S. (2023). [Considerations for meaningful sign language machine translation based on glosses](https://aclanthology.org/2023.acl-short.60/). ACL 2023.

Neidle, C., Opoku, A., and Metaxas, D. (2022). [ASL video corpora and Sign Bank: Resources available through the American Sign Language Linguistic Research Project](https://arxiv.org/abs/2201.07899).

Sincan, O. M., Camgoz, N. C., and Bowden, R. (2023). [Is context all you need? Scaling neural sign language translation to large domains of discourse](https://openaccess.thecvf.com/content/ICCV2023W/ACVR/papers/Sincan_Is_Context_all_you_Need_Scaling_Neural_Sign_Language_Translation_ICCVW_2023_paper.pdf). ICCV Workshops 2023.

Tanzer, G., Shengelia, M., Harrenstien, K., and Uthus, D. (2024). [Reconsidering sentence-level sign language translation](https://aclanthology.org/2024.emnlp-main.360/). EMNLP 2024.

Yin, K., Moryossef, A., Hochgesang, J., Goldberg, Y., and Alikhani, M. (2021). [Including signed languages in natural language processing](https://aclanthology.org/2021.acl-long.570/). ACL 2021.

Zhang, H., Shalev-Arkushin, R., Baltatzis, V., Gillis, C., Laput, G., Kushalnagar, R., Quandt, L. C., Findlater, L., Bedri, A., and Lea, C. (2025). [Towards AI-driven sign language generation with non-manual markers](https://doi.org/10.1145/3706598.3713855). CHI 2025.

## Acknowledgments

We thank Professor Mike and Professor Richard Ladner for their guidance during the independent study.
