import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

ROOT = Path(__file__).resolve().parents[2]

def build_prompt(record):
    if int(record["q_type"]) == 2:
        instruction = (
            "다음 의료 질문에 한국어로 답하세요. "
            "핵심 정답만 한 문장으로 작성하세요. "
            "질문을 반복하거나 제목·목록·배경 설명을 덧붙이지 마세요."
        )
    elif int(record["q_type"]) == 3:
        instruction = (
            "다음 의료 질문에 한국어로 답하세요. "
            "질문이 요구한 핵심 내용을 3~5문장 이내로 간결하게 작성하세요. "
            "질문을 반복하거나 제목·목록·환자 정보 요약을 덧붙이지 마세요."
        )
    else:
        raise ValueError("Unknown question type")

    return instruction + "\n\n[질문]\n" + record["question"]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split", choices=["valid", "test"], required=True
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--run-name", required=True
    )
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if args.limit < 0:
        raise ValueError("Invalid limit")

    cfg = json.loads(
        (ROOT / "dpo/configs/dpo_settings.json")
        .read_text(encoding="utf-8-sig")
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")

    checkpoint = Path(args.checkpoint).resolve()

    if not (checkpoint / "adapter_config.json").exists():
        raise FileNotFoundError("LoRA checkpoint not found")

    source = ROOT / "data/private" / (args.split + ".jsonl")

    with source.open(encoding="utf-8-sig") as f:
        records = [
            json.loads(line) for line in f if line.strip()
        ]

    expected = 288 if args.split == "valid" else 366

    if len(records) != expected:
        raise ValueError("Evaluation split size mismatch")

    if len({str(r["record_id"]) for r in records}) != expected:
        raise ValueError("Duplicate record IDs")

    if args.limit:
        records = records[:args.limit]

    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model_id"],
        revision=cfg["model_revision"],
        trust_remote_code=True
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        cfg["model_id"],
        revision=cfg["model_revision"],
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
        attn_implementation="eager"
    )

    model = PeftModel.from_pretrained(base, str(checkpoint))
    model.eval()
    model.config.use_cache = True

    output = ROOT / "work/dpo/eval" / args.run_name
    output.mkdir(parents=True, exist_ok=True)

    suffix = f"_limit{args.limit}" if args.limit else ""
    target = output / (
        "dpo_" + args.split + suffix + ".jsonl"
    )

    if target.exists():
        raise FileExistsError(target)

    with target.open("x", encoding="utf-8") as f:
        for index, record in enumerate(records, 1):
            prompt = build_prompt(record)

            inputs = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt"
            ).to(model.device)

            with torch.inference_mode():
                generated = model.generate(
                    input_ids=inputs,
                    attention_mask=torch.ones_like(inputs),
                    max_new_tokens=512,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id
                )

            tokens = generated[0, inputs.shape[1]:]

            answer = tokenizer.decode(
                tokens, skip_special_tokens=True
            ).strip()

            eos = model.generation_config.eos_token_id
            eos_ids = eos if isinstance(eos, list) else [eos]

            truncated = (
                len(tokens) >= 512
                and int(tokens[-1]) not in eos_ids
            )

            row = {
                **record,
                "split": args.split,
                "generation_index": 0,
                "answer": answer,
                "input_prompt": prompt,
                "model_id": cfg["model_id"],
                "model_revision": cfg["model_revision"],
                "prompt_version": cfg["prompt_version"],
                "method": "DPO",
                "run_name": args.run_name,
                "input_tokens": inputs.shape[1],
                "checkpoint": str(checkpoint),
                "generated_tokens": len(tokens),
                "truncated": truncated,
                "generation_config": {
                    "do_sample": False,
                    "max_new_tokens": 512
                }
            }

            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()

            print(f"{index}/{len(records)}", flush=True)

    print("Saved:", target)

if __name__ == "__main__":
    main()
