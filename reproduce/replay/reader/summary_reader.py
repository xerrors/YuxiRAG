"""Reproduce Table 5's rank-fusion results and the comparisons in the text."""
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import mean

DATASETS = {"musique": "MuSiQue", "2wiki": "2Wiki", "hotpot": "HotpotQA"}
ROWS = {"A": "Initial  Question", "B": "Initial  Joint",
        "C": "Pooled   Question", "D": "Pooled   Joint"}
METRICS = ("RD", "CD", "R5", "C5", "EM", "F1")


def change(rows, after, before, key):
    return 100 * mean(row[after][key] - row[before][key] for row in rows)


def main():
    path = Path(__file__).with_name("metrics.json")
    data = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
    assert set(data) == set(DATASETS)
    # The fixed-pool question-only arm includes the final 343-answer update.
    expected = {None: ("32.90", "39.81"), 2: ("45.17", "52.80"),
                3: ("26.58", "34.30"), 4: ("6.63", "9.76")}
    for hop, reference in expected.items():
        rows = [r["C"] for r in data["musique"] if hop is None or r["hop"] == hop]
        for key, target in zip(("EM", "F1"), reference):
            value = 100 * mean(Decimal(r[key]) for r in rows)
            assert value.quantize(Decimal(".01"), rounding=ROUND_HALF_UP) == Decimal(target)
    print("Candidate coverage and Table 5 rank fusion (%)")
    print("Dataset   Pool     Score         R@D     C@D     R@5     C@5      EM      F1")
    for ds, name in DATASETS.items():
        rows = data[ds]
        assert len(rows) == 1000
        for a, b in ("AB", "CD"):
            assert all(r[a][k] == r[b][k] for r in rows for k in ("RD", "CD"))
        for code, label in ROWS.items():
            assert all(0 <= r[code][k] <= 1 for r in rows for k in METRICS)
            values = [(100 * mean(Decimal(r[code][k]) for r in rows)).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP) for k in METRICS]
            print(f"{name:10}{label:19}" + "".join(f"{x:8.2f}" for x in values))

    print("\nComplete only after pooling and complete only before pooling")
    print("Dataset    Pooled only  Initial only  Complete top five (Question / Joint)")
    for ds, name in DATASETS.items():
        rows = data[ds]
        pooled = [r for r in rows if r["C"]["CD"] and not r["A"]["CD"]]
        initial = [r for r in rows if r["A"]["CD"] and not r["C"]["CD"]]
        q, j = (sum(r[k]["C5"] for r in pooled) for k in "CD")
        print(f"{name:10}{len(pooled):12}{len(initial):14}  "
              f"{q}/{len(pooled)} ({100*q/len(pooled):.2f}%) / "
              f"{j}/{len(pooled)} ({100*j/len(pooled):.2f}%)")

    print("\nIncomplete YuxiRAG results (% of all questions)")
    print("Dataset   Incomplete pool   Complete pool but incomplete top five")
    for ds, name in DATASETS.items():
        rows = [r["D"] for r in data[ds]]
        assert all(row["C5"] <= row["CD"] for row in rows)
        missing = 100 * mean(1 - row["CD"] for row in rows)
        dropped = 100 * mean(row["CD"] - row["C5"] for row in rows)
        print(f"{name:10}{missing:15.2f}{dropped:40.2f}")

    print("\nAnswer F1 change (percentage points)")
    print("Dataset   Pooled minus Initial (Joint)   Joint minus Question (Pooled)")
    for ds, name in DATASETS.items():
        rows = data[ds]
        print(f"{name:10}{change(rows, 'D', 'B', 'F1'):+28.2f}{change(rows, 'D', 'C', 'F1'):+32.2f}")

    print("\nTable 13. MuSiQue retrieval and answer quality by hop count (%)")
    print("Hops    n    Pool     Score         R@D     C@D     R@5     C@5      EM      F1")
    for hop, count in ((2, 518), (3, 316), (4, 166)):
        rows = [r for r in data["musique"] if r["hop"] == hop]
        assert len(rows) == count
        for code in "ACBD":
            values = [(100 * mean(Decimal(r[code][k]) for r in rows)).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP) for k in METRICS]
            print(f"{hop:4}{count:5}    {ROWS[code]:19}" + "".join(f"{x:8.2f}" for x in values))

    print("\nMuSiQue by hop count (percentage points)")
    print("             Pooled minus Initial (Question)    Joint minus Question (Pooled)")
    print("Hops    n                R@D            R@5                               F1")
    for hop, count in ((2, 518), (3, 316), (4, 166)):
        rows = [r for r in data["musique"] if r["hop"] == hop]
        assert len(rows) == count
        print(f"{hop:4}{count:5}{change(rows, 'C', 'A', 'RD'):+19.2f}"
              f"{change(rows, 'C', 'A', 'R5'):+15.2f}{change(rows, 'D', 'C', 'F1'):+33.2f}")
        if hop == 4:
            question, joint = [100 * mean(r[code]["C5"] for r in rows) for code in "CD"]
            print(f"Four-hop C@5, pooled candidates, Question {question:.2f}%, Joint {joint:.2f}%")


if __name__ == "__main__":
    main()
