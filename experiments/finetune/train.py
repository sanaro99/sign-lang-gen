"""Fine-tune a small open model on the pairs from make_data.py, with Unsloth (LoRA).

    python experiments/finetune/train.py --data data/finetune/run-01 --out data/finetune/run-01/e4b --max-steps 20
    python experiments/finetune/train.py --data data/finetune/run-01 --out data/finetune/run-01/e4b-full --gguf q4_k_m

The first command is a smoke test. Needs a GPU and Unsloth (README.md, "Install"). The trained weights learned
from research-only data, so they stay in the gitignored data/ folder and are not for a product.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="unsloth/gemma-4-E4B-it", help="the model GenSL runs today, by default")
    p.add_argument("--chat-template", default="gemma-4")
    p.add_argument("--user-marker", default="<|turn>user\n", help="text that opens a user turn in the template")
    p.add_argument("--model-marker", default="<|turn>model\n", help="text that opens the model's turn")
    p.add_argument("--max-seq-length", type=int, default=512)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--accumulate", type=int, default=4)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--max-steps", type=int, default=-1, help="stop early, for a smoke test")
    p.add_argument("--no-4bit", action="store_true", help="16-bit LoRA, when there is memory to spare")
    p.add_argument("--keep-bos", action="store_true", help="only if the start-of-text check below says so")
    p.add_argument("--gguf", nargs="*", default=[], help="also export for Ollama, llama.cpp or Unsloth Studio")
    args = p.parse_args()

    data, out = Path(args.data), Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; give a new folder")

    # Unsloth must be imported before trl and transformers, which it patches.
    from unsloth import FastModel, is_bfloat16_supported  # noqa: I001
    from unsloth.chat_templates import get_chat_template, train_on_responses_only
    import torch
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    model, tokenizer = FastModel.from_pretrained(
        model_name=args.model, max_seq_length=args.max_seq_length, load_in_4bit=not args.no_4bit)
    model = FastModel.get_peft_model(
        model, r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, bias="none", random_state=args.seed,
        finetune_vision_layers=False, finetune_language_layers=True,
        finetune_attention_modules=True, finetune_mlp_modules=True)
    tokenizer = get_chat_template(tokenizer, chat_template=args.chat_template)

    def render(batch):
        texts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
                 for m in batch["messages"]]
        return {"text": texts if args.keep_bos else [t.removeprefix("<bos>") for t in texts]}

    sets = load_dataset("json", data_files={s: str(data / f"{s}.jsonl") for s in ("train", "val")})
    sets = sets.map(render, batched=True, remove_columns=["messages"])

    bf16 = is_bfloat16_supported()
    trainer = SFTTrainer(
        model=model, tokenizer=tokenizer, train_dataset=sets["train"], eval_dataset=sets["val"],
        args=SFTConfig(
            output_dir=str(out / "checkpoints"), dataset_text_field="text", max_length=args.max_seq_length,
            per_device_train_batch_size=args.batch, per_device_eval_batch_size=args.batch,
            gradient_accumulation_steps=args.accumulate, num_train_epochs=args.epochs, max_steps=args.max_steps,
            learning_rate=args.lr, warmup_steps=0.05, weight_decay=0.01, lr_scheduler_type="cosine",
            optim="adamw_8bit", bf16=bf16, fp16=not bf16, logging_steps=5, seed=args.seed, report_to="none",
            eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
            load_best_model_at_end=args.max_steps < 0, metric_for_best_model="eval_loss"))
    trainer = train_on_responses_only(trainer, instruction_part=args.user_marker, response_part=args.model_marker)

    # Tokenizing usually adds <bos>, but this has changed between releases. Two of them damage Gemma's output.
    bos = getattr(tokenizer, "tokenizer", tokenizer).bos_token_id
    starts = list(trainer.train_dataset[0]["input_ids"]).count(bos)
    if bos is not None and starts != 1:
        raise SystemExit(f"Training text has {starts} <bos> tokens, not 1: {'drop' if args.keep_bos else 'add'} --keep-bos")
    # If the markers don't match the template, every label is masked and training silently learns nothing.
    learned = [[t for t in row["labels"] if t != -100] for row in trainer.train_dataset.select(range(3))]
    if not all(learned):
        raise SystemExit("No gloss tokens are being trained on: --user-marker/--model-marker do not match the template")
    print("Trained on, for the first row:", repr(tokenizer.decode(learned[0])))

    started = time.time()
    result = trainer.train()
    minutes = round((time.time() - started) / 60, 1)
    model.save_pretrained(str(out / "adapter"))
    tokenizer.save_pretrained(str(out / "adapter"))
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        sha = "unknown"
    (out / "run.json").write_text(json.dumps({
        "args": vars(args), "gitSha": sha, "minutes": minutes, "trainLoss": result.training_loss,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "not CUDA", "torch": torch.__version__,
        "dataStats": json.loads((data / "stats.json").read_text(encoding="utf-8")),
        "trainSha256": hashlib.sha256((data / "train.jsonl").read_bytes()).hexdigest(),
        "log": trainer.state.log_history}, indent=2), encoding="utf-8")
    print(f"Trained in {minutes} min -> {out / 'adapter'}")
    for method in args.gguf:
        model.save_pretrained_gguf(str(out / "gguf"), tokenizer, quantization_method=method)


if __name__ == "__main__":
    main()
