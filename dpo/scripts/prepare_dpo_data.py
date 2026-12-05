import json
from pathlib import Path
from collections import Counter, defaultdict
from itertools import product

ROOT = Path(__file__).resolve().parents[2]

SOURCE = ROOT / "common/data/all_answers_with_review_overlay.jsonl"
OUTPUT = ROOT / "work/dpo/train_pairs.jsonl"
REPORT = ROOT / "dpo/reports/pair_summary.json"

def read_rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(s) for s in f if s.strip()]

rows = read_rows(SOURCE)
train = read_rows(ROOT / "data/private/train.jsonl")

assert len(rows) == 12990
assert len(train) == 2598
assert len({
    (str(r["record_id"]), r["generation_index"])
    for r in rows
}) == 12990

counts = Counter(str(r["record_id"]) for r in rows)

assert len(counts) == 2598
assert set(counts.values()) == {5}
assert set(counts) == {str(r["record_id"]) for r in train}
assert all(r["split"] == "train" for r in rows)

overlay_count = sum(
    r["review_overlay"]["needs_review"] is True
    for r in rows
)

print("Review overlay count:", overlay_count)

assert overlay_count == 1202, "Review count mismatch"

groups = defaultdict(list)
excluded = Counter()

for r in rows:
    overlay = r["review_overlay"]
    judge = r.get("judge") or {}

    if overlay["needs_review"] is not False:
        excluded["review_overlay"] += 1
        continue

    if r.get("truncated"):
        excluded["truncated"] += 1
        continue

    if not r["answer"].strip():
        excluded["empty_answer"] += 1
        continue

    if r.get("review_reasons"):
        excluded["review_reasons"] += 1
        continue

    if judge.get("generation_failure"):
        excluded["generation_failure"] += 1
        continue

    if r["provisional_label"] not in ["정답", "오답"]:
        excluded["other_label"] += 1
        continue

    groups[str(r["record_id"])].append(r)

pairs = []
used_questions = set()
eligible = Counter()

for record_id, group in groups.items():
    prompts = {r["input_prompt"] for r in group}

    if len(prompts) != 1:
        raise ValueError("Prompt mismatch: " + record_id)

    chosen = {
        r["answer"].strip()
        for r in group
        if r["provisional_label"] == "정답"
    }

    rejected = {
        r["answer"].strip()
        for r in group
        if r["provisional_label"] == "오답"
    }

    conflicts = chosen & rejected
    chosen -= conflicts
    rejected -= conflicts

    eligible["chosen"] += len(chosen)
    eligible["rejected"] += len(rejected)

    if not chosen or not rejected:
        continue

    used_questions.add(record_id)

    for c, r in product(sorted(chosen), sorted(rejected)):
        pairs.append({
            "record_id": record_id,
            "prompt": next(iter(prompts)),
            "chosen": c,
            "rejected": r
        })

assert pairs, "No valid preference pairs"

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
REPORT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", encoding="utf-8") as f:
    for pair in pairs:
        f.write(json.dumps(pair, ensure_ascii=False) + "\n")

summary = {
    "source_answers": len(rows),
    "source_questions": len(counts),
    "review_overlay_count": overlay_count,
    "excluded_by_first_reason": dict(excluded),
    "eligible_unique_answers": dict(eligible),
    "training_questions": len(used_questions),
    "training_pairs": len(pairs),
    "pair_policy": "all_unique_correct_wrong_combinations_within_same_question",
    "provisional_labels": True
}

REPORT.write_text(
    json.dumps(summary, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print(json.dumps(summary, ensure_ascii=False, indent=2))
print("DPO preference pairs saved")
