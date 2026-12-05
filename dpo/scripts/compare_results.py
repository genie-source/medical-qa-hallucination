import argparse
import json
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

parser = argparse.ArgumentParser()
parser.add_argument("--run-name", required=True)
parser.add_argument("--split", choices=["valid", "test"], required=True)
args = parser.parse_args()

def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

baseline = load(
    ROOT / "common/reports/baseline_metrics_provisional.json"
)

dpo_path = (
    ROOT / "work/dpo/judging"
    / args.run_name / args.split
    / "dpo_metrics_provisional.json"
)

if not dpo_path.exists():
    raise FileNotFoundError("DPO evaluation is not completed")

dpo = load(dpo_path)

labels = ["정답", "오답", "거절", "검토 필요"]
categories = ["all", "short_answer", "descriptive"]

results = []

for category in categories:
    before = baseline[args.split][category]
    after = dpo[args.split][category]

    if before["total"] != after["total"]:
        raise ValueError("Evaluation size mismatch")

    if not before["complete"] or not after["complete"]:
        raise ValueError("Incomplete evaluation")

    for label in labels:
        b = before["rates_over_all_percent"][label]
        a = after["rates_over_all_percent"][label]

        results.append({
            "split": args.split,
            "category": category,
            "metric": label,
            "baseline_percent": round(b, 4),
            "dpo_percent": round(a, 4),
            "change_pp": round(a - b, 4),
            "questions": before["total"]
        })

output = ROOT / "dpo/reports"
output.mkdir(parents=True, exist_ok=True)

name = f"comparison_{args.run_name}_{args.split}"

with (output / f"{name}.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

report = {
    "run_name": args.run_name,
    "split": args.split,
    "provisional": True,
    "results": results
}

training_path = (
    output / f"training_{args.run_name}_summary.json"
)

if training_path.exists():
    report["training"] = load(training_path)

(output / f"{name}.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

for r in results:
    print(
        f"{r['category']} | {r['metric']} | "
        f"{r['baseline_percent']:.2f}% -> "
        f"{r['dpo_percent']:.2f}% | "
        f"{r['change_pp']:+.2f}%p"
    )

print("Comparison saved")
print("오답률은 환각률과 동일하지 않습니다.")
