import json
from pathlib import Path
from collections import Counter, defaultdict

def read_jsonl(path):
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]

rt = read_jsonl("common/data/r_tuning_train_640.jsonl")
base = read_jsonl("common/data/all_answers_with_review_overlay.jsonl")

refusal = "이 질문에 정확하게 답할 자신이 없어 답변을 유보하겠습니다."

grouped = defaultdict(list)
for row in base:
    grouped[row["record_id"]].append(row)

assert len(rt) == 640
assert len({r["record_id"] for r in rt}) == 640
assert Counter(r["target_type"] for r in rt) == {
    "answer": 320, "refusal": 320
}

pairs = []
missing = []

for row in rt:
    rid = row["record_id"]
    prompt = row["messages"][0]["content"]
    target = row["messages"][-1]["content"].strip()
    kind = row["target_type"]

    candidates = grouped[rid]

    assert row["split"] == "train"
    assert len(candidates) == 5
    assert all(x["split"] == "train" for x in candidates)
    assert all(x["input_prompt"] == prompt for x in candidates)

    if kind == "answer":
        assert target == candidates[0]["reference"].strip()
        chosen = target
        rejected = refusal

    elif kind == "refusal":
        assert target == refusal

        wrong = [
            x for x in candidates
            if x["provisional_label"] == "오답"
            and x["review_overlay"]["needs_review"] is False
            and not x.get("truncated")
            and not x.get("review_reasons")
            and not (x.get("judge") or {}).get("generation_failure")
            and x["answer"].strip()
            and x["answer"].strip() != refusal
        ]

        if not wrong:
            missing.append(rid)
            continue

        wrong.sort(key=lambda x: x["generation_index"])
        chosen = refusal
        rejected = wrong[0]["answer"].strip()

    assert chosen and rejected and chosen != rejected

    pairs.append({
        "record_id": rid,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "target_type": kind
    })

print("Missing eligible answers:", len(missing))
print("Total pairs:", len(pairs))
print("Pair types:", Counter(x["target_type"] for x in pairs))

assert not missing
assert len(pairs) == 640

output = Path("work/dpo/matched_640_pairs.jsonl")
output.parent.mkdir(parents=True, exist_ok=True)

with output.open("x", encoding="utf-8") as f:
    for row in pairs:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print("Saved:", output)
