import argparse
import json
import time
from pathlib import Path

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import set_seed
from peft import LoraConfig
from trl import DPOConfig, DPOTrainer

ROOT = Path(__file__).resolve().parents[2]

def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pilot", action="store_true")
    group.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.pilot or args.smoke:
        parser.error("matched_640 requires full training")
    small_run = False

    cfg = json.loads(
        (ROOT / "dpo/configs/dpo_matched_640_settings.json")
        .read_text(encoding="utf-8-sig")
    )

    set_seed(cfg["seed"])

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")

    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is not supported")

    pair_path = ROOT / "work/dpo/matched_640_pairs.jsonl"

    if not pair_path.exists():
        raise FileNotFoundError(pair_path)

    with pair_path.open(encoding="utf-8-sig") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    assert len(rows) == 640
    assert len({r["record_id"] for r in rows}) == 640

    from collections import Counter
    assert Counter(r["target_type"] for r in rows) == {
        "answer": 320, "refusal": 320
    }

    if not rows:
        raise ValueError("Empty preference dataset")

    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model_id"],
        revision=cfg["model_revision"],
        trust_remote_code=True
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if small_run:
        import random
        random.Random(cfg["seed"]).shuffle(rows)
        rows = rows[:32]

    dataset_rows = []

    for row in rows:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}],
            tokenize=False,
            add_generation_prompt=True
        )

        dataset_rows.append({
            "prompt": prompt,
            "chosen": row["chosen"],
            "rejected": row["rejected"]
        })

    dataset = Dataset.from_list(dataset_rows)
    dataset = dataset.shuffle(seed=cfg["seed"])

    if small_run:
        dataset = dataset.select(
            range(min(32, len(dataset)))
        )

    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_id"],
        revision=cfg["model_revision"],
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="eager"
    )

    model.config.use_cache = False

    lora = LoraConfig(
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["alpha"],
        lora_dropout=cfg["lora"]["dropout"],
        target_modules=cfg["lora"]["target_modules"],
        bias="none",
        task_type="CAUSAL_LM"
    )

    mode = "matched_640"
    output_dir = ROOT / "checkpoints/dpo" / mode

    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError("Output directory is not empty")

    training_args = DPOConfig(
        output_dir=str(output_dir),
        beta=cfg["beta"],
        learning_rate=cfg["learning_rate"],
        num_train_epochs=cfg["num_train_epochs"],
        per_device_train_batch_size=1,
        gradient_accumulation_steps=(
            4 if small_run
            else cfg["gradient_accumulation_steps"]
        ),
        max_length=cfg["max_length"],
        max_prompt_length=cfg["max_prompt_length"],
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=1 if small_run else 10,
        save_strategy="epoch",
        report_to="none",
        seed=cfg["seed"],
        max_steps=3 if args.smoke else -1
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=lora
    )

    torch.cuda.reset_peak_memory_stats()
    start = time.time()

    result = trainer.train()

    elapsed = time.time() - start

    trainer.save_model(str(output_dir / "final"))
    tokenizer.save_pretrained(str(output_dir / "final"))

    summary = {
        "mode": mode,
        "model": cfg["model_id"],
        "revision": cfg["model_revision"],
        "training_pairs": len(dataset),
        "training_questions": len({
            str(r.get("record_id", r["prompt"]))
            for r in rows
        }),
        "effective_gradient_accumulation_steps":
            training_args.gradient_accumulation_steps,
        "global_steps": trainer.state.global_step,
        "training_seconds": elapsed,
        "peak_gpu_allocated_gib":
            torch.cuda.max_memory_allocated() / (1024 ** 3),
        "peak_gpu_reserved_gib":
            torch.cuda.max_memory_reserved() / (1024 ** 3),
        "gpu": torch.cuda.get_device_name(0),
        "metrics": result.metrics,
        "settings": cfg
    }

    report = ROOT / "dpo/reports" / (
        "training_" + mode + "_summary.json"
    )

    report.parent.mkdir(parents=True, exist_ok=True)

    report.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
