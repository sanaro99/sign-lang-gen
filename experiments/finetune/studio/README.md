# Training in Unsloth Studio on the laptop

Two settings files, `smoke.yaml` (does it work here?) and `run-01.yaml` (the first real run). They were checked
against the settings validator inside Unsloth 2026.12.16. `smoke.yaml` passed on the laptop on 2026-12-24 (see "What the smoke run showed"). `run-01.yaml` finished on 2026-12-26 (see "What run 01 showed").

## Steps

1. **Free memory.** Stop GenSL and unload any chat model: the graphics chip shares the laptop's 32 GB. Plug in the
   charger and turn off sleep.
2. **Update Studio** (`unsloth studio update`), then start it from PowerShell with two settings that this Intel laptop needs.
   They last only as long as that window:

   ```powershell
   $env:UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS='1'; $env:UNSLOTH_COMPILE_DISABLE='1'; unsloth studio -p 8888
   ```

   Without the first, the model does not load. Without the second, it trains on wrong numbers and **Studio still says
   "Training completed"**. Open Train.
3. **Model:** type `unsloth/gemma-4-E4B-it`, not the `-GGUF` one, which is for running and not for training. **Method:** QLoRA.
   The first run downloads several GB from huggingface.co, which some networks block for this laptop.
4. **Data:** upload `data/finetune/run-01/train.jsonl`, and `val.jsonl` as the evaluation file. The format should be
   detected as ChatML. If Studio asks you to map image columns, the model type is on Vision: set it to Text.
5. **Settings:** use Upload to load `smoke.yaml`. Compare the screen with the table below, because Studio fills in its own defaults
   when the model changes, so choose the model first and load the file second.
6. **Start.** When the smoke run finishes, check in the log that every loss is a number, not `nan`. A full run is about 250 steps
   plus 10 evaluations. Then load `run-01.yaml` and start it.
7. **Export** the result as GGUF, `Q4_K_M`. This step needs the full-size model, so expect another large download and
   a lot of memory.

## Why each setting

| Setting | Value | Studio's default for this model | Why |
|---|---|---|---|
| Learning rate | 0.0001 | **0.001** | Studio's preset is a 30-step demo and is ten times too fast for this. Both published English-to-gloss fine-tunes we found used 0.0001 [1, 2]; Unsloth suggests starting at 0.0002 [3], which is our second run |
| Length of training | 3 epochs | **30 steps** | 30 steps would not see half the data. Unsloth suggests 1 to 3 epochs, and [1] used 3 |
| Evaluate / stop early | every 10% of the run, stop after 3 without improvement | off | With 1,343 pairs the model can memorise. Studio keeps the weights with the lowest validation loss |
| Target modules | the 7 named ones | **all-linear** | In Unsloth's code `all-linear` also turns on training of the vision part, which gloss does not use |
| Vision layers | off | on | Same reason |
| Rank / alpha | 16 / 32 | 8 / 8 | The same pair as [1] and [2] |
| Dropout | 0.05 | 0 | Small data. [1] used 0.10, [2] 0.05 |
| Weight decay | 0.01 | 0.001 | Unsloth's advice, and [1] |
| Batch x accumulation | 2 x 8 | 2 x 4 | 16 sentences per update, as in [1]. 4 x 4 gives the same updates but needs more memory, and 2 x 8 already fills the laptop |
| Warm-up | 13 steps | 5 | 5% of about 250 steps |
| Schedule | cosine | linear | Either is fine. Not worth a run of its own |
| Context length | 512 | 2048 | Our longest row is 913 characters (`longestRowChars` in `stats.json`); below about 1,500 is safe |
| Optimizer | AdamW (PyTorch) | AdamW 8-bit | The 8-bit one does not work on Intel graphics. Studio would switch it by itself; naming it keeps the record honest |
| Packing | off | off | Intel's own example has it off, and it would change how many sentences are in an update |
| Train on completions | on | on | Learn from the gloss only, not from the prompt |
| Gradient checkpointing | unsloth | unsloth | Saves memory |
| Seed | 3407 | 3407 | Repeat the best run with another seed before believing a small gain |

**The prompt matters for time.** The training prompt is one line (`prompts/finetuned_gloss.md`), not the long rule sheet
the untrained model needs. The rule sheet is about 2,700 characters against about 125, for an answer of a few words, so nearly all of
the training time would go into rereading it. The trained model must be served with the same one-line prompt.

## What the smoke run showed

Laptop with Intel Arc 140T and 32 GB, driver 32.0.101.9261, PyTorch 2.10.0+xpu, Unsloth 2026.12.16, both settings on.

| | |
|---|---|
| Training loss | 6.15 at step 1, 3.82 at step 10, all valid |
| Validation loss | 4.26 at step 5, 3.89 at step 10 |
| Time | 17.6 s per step, about 37 s per evaluation, so about 85 minutes for a full run |
| Peak graphics memory | 18.2 GiB for the whole chip, including what Windows uses |
| Free RAM | 21.9 GB before the start, close to 0 at the lowest |

This shows that training works here. Ten steps say nothing about gloss quality.

## What run 01 showed

Training stopped by itself at step 234 of 252, after three checks without improvement. Studio kept the weights from step 156.

| Step | Training loss (mean of the last 26 steps) | Validation loss |
|---|---|---|
| 26 | 3.94 | 2.191 |
| 52 | 1.99 | 1.557 |
| 78 | 1.58 | 1.330 |
| 104 | 1.30 | 1.230 |
| 130 | 1.08 | 1.167 |
| **156** | **1.01** | **1.119 (kept)** |
| 182 | 0.89 | 1.172 |
| 208 | 0.77 | 1.146 |
| 234 | 0.81 | 1.146 |

It took 98 minutes at about 21.6 s per step, and free RAM touched zero. After step 156 only the training loss kept falling, so
more epochs on the same data are unlikely to help. Scores are in `../README.md`.

**Do not judge the model in Studio's chat on this laptop.** With the generation cache on, PyTorch on this chip writes nonsense,
also with the untrained Gemma. Score it through llama.cpp, which GenSL uses, or with the cache off.

## What run 02 showed

`run-02.yaml`, 2026-12-28: every prompt carries 4 similar training pairs and the sign hints. It ran all 168 steps in 3 hours 9 minutes. Validation loss
fell from 1.998 at step 17 to 1.092 at step 168, the step kept, and had almost stopped falling. It cannot be compared with run 01's 1.119, because
the prompts differ. Scores are in `../README.md`.

**Memory fix.** These longer rows first left almost no free RAM, with 8 examples and with 4. Unsloth empties PyTorch's cache only every 250 steps, so
unused memory stays taken. With `torch_empty_cache_steps` set to 1 the peak fell from 19.2 to 16.0 GB, 5.5 to 9.5 GB of RAM stayed free, steps took about 10% longer and
the losses were identical. Studio has no setting for it. We set it from a small startup file that only our own Studio process loaded.

## If it does not work

| What you see | Try |
|---|---|
| Out of memory while loading, with plenty free | Intel's driver refuses single blocks above about 4 GiB. Set `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1` (step 2) |
| Loss is `nan`, or far too high | `torch.compile` gives wrong results for this model on this chip: with it on, 498 of 516 gradients were bad; with it off, none. Set `UNSLOTH_COMPILE_DISABLE=1` (step 2) |
| Out of memory while training | Close apps. Then `unsloth/gemma-4-E2B-it`. Windows gives the graphics chip about 57% of RAM; Intel's page shows how to raise that [4] |
| Minutes per step | 4-bit training on Intel under Windows has been reported as unusably slow for one user, who got 11 to 15 s per step in WSL2 [5]. Try E2B with method LoRA (16-bit) instead of QLoRA |
| Crash at start | `unsloth studio update` first: a Windows crash with these signs was fixed this autumn, though the reporter still had trouble [6]. Then Intel's install page [4]: long paths, Level Zero SDK |
| Loss of 13 to 15 at the start | Normal for E2B and E4B, according to Unsloth's Gemma 4 page |
| Validation loss rises from the start | Learning rate 0.00005 |

By Studio's own formula, E4B should need about 11 GB and E2B about 8 GB with these settings. That formula was
fitted on NVIDIA cards, so trust the smoke run over it.

## After the first run

Change one thing at a time, and choose by validation loss and by sign F1 on `val.jsonl`. **Never choose by the 643 test sentences.**
`val.jsonl` is narrow (126 pairs from 4 ASLLRP documents), so treat small differences as ties.

1. Learning rate 0.0002.
2. The better of the two with dropout 0.10.
3. The best one again with seed 1, to see how much is luck.

Then score the winner once against today's model (`../README.md`).

## Sources

1. AxoloTux at MSLG-SPA 2026: Qwen 3.5 9B, Spanish to Mexican Sign Language gloss.
2. A second MSLG-SPA 2026 system: Qwen 2.5, rank 16, alpha 32, dropout 0.05, 4 epochs, 0.0001.
3. https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide
4. https://unsloth.ai/docs/get-started/install/intel
5. https://github.com/Horn-Studio/Intel_UnslothFix
6. https://github.com/unslothai/unsloth/issues/15583
