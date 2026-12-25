"""Reproduce the retrieval controls in Table 4 from support counts."""
import csv
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
DATASETS = {"musique": "MuSiQue", "2wiki": "2Wiki", "hotpot": "HotpotQA"}
PLANS = {
    "question_only": "Question only",
    "shuffled_e0": "Shuffled evidence",
    "aligned": "Matched evidence (YuxiRAG)",
    "multiquery_dense": "Matched evidence (dense)",
}


def main():
    reader = json.loads((ROOT / "metrics.json").read_text(encoding="utf-8"))
    groups = {(ds, plan): [] for ds in DATASETS for plan in PLANS}
    with (ROOT / "controls.csv").open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            ds, plan = row["dataset"], row["plan"]
            group = groups[ds, plan]
            index = int(row["item"]) - 1
            required, pool, top = (int(row[k]) for k in ("required", "candidate_hits", "top5_hits"))
            assert index == len(group) and int(row["D"]) >= 5
            assert required > 0 and 0 <= top <= pool <= required
            if plan == "aligned":
                scores = reader[ds][index]["D"]
                assert [scores[k] for k in ("RD", "CD", "R5", "C5")] == [
                    pool / required, int(pool == required), top / required, int(top == required)
                ]
            group.append((Decimal(pool) / required, Decimal(top) / required, Decimal(top == required)))

    print("Table 4 (%)")
    print("Dataset   Configuration                   R@D     R@5     C@5")
    for (ds, plan), rows in groups.items():
        assert len(rows) == 1000
        values = [(100 * mean(column)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                  for column in zip(*rows)]
        print(f"{DATASETS[ds]:10}{PLANS[plan]:28}" + "".join(f"{x:8.2f}" for x in values))


if __name__ == "__main__":
    main()
