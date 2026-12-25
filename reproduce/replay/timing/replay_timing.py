"""Reproduce Table 7 from the recorded stage times, excluding two warmups per dataset."""
import csv
from pathlib import Path
from statistics import mean, median, quantiles

DATASETS = {"musique": "MuSiQue", "2wiki": "2Wiki", "hotpotqa": "HotpotQA"}


def main():
    with Path(__file__).with_name("timings.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 306
    print("Table 7 (milliseconds per question) and mean number of scored pairs")
    print("             Stage means               Sum per question")
    print("Dataset     Initial   Pooled  Ranking     Mean   Median      P95    Pairs")
    costs = []
    for ds, name in DATASETS.items():
        records = [{k: int(v) for k, v in row.items() if k != "dataset"}
                   for row in rows if row["dataset"] == ds]
        assert [r["position"] for r in records] == list(range(102))
        for r in records:
            assert r["warmup"] == (r["position"] < 2) and r["all_checks_passed"] == 1
            assert r["initial_ns"] + r["pooled_ns"] + r["rrf_ns"] == r["sum_ns"]
            assert r["first_pairs"] == max(60, r["D"])
            assert r["final_pairs"] % r["D"] == 0 and 1 <= r["final_pairs"] // r["D"] <= r["m"] + 1
        timed = records[2:]
        stages = [mean(r[k] for r in timed) for k in ("initial_ns", "pooled_ns", "rrf_ns")]
        sums = [r["sum_ns"] for r in timed]
        p95 = quantiles(sums, n=100, method="inclusive")[94]
        values = [*stages, mean(sums), median(sums), p95]
        pairs = mean(r["first_pairs"] + r["final_pairs"] for r in timed)
        costs.append((name, *(mean(r[field] for r in timed)
                              for field in ("first_pairs", "D", "final_pairs"))))
        print(f"{name:10}" + "".join(f"{v / 1_000_000:9.3f}" for v in values) + f"{pairs:9.2f}")


    print("Mean scored pairs per question: initial / question-only final / joint final")
    for ds, initial, question, joint in costs:
        print(f"{ds:10} {initial:.2f}  {question:.2f}  {joint:.2f}")


if __name__ == "__main__":
    main()
