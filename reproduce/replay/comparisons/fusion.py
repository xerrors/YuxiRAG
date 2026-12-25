"""Reproduce Table 11 from per-question, fixed-pool top-five completion flags."""
import gzip
import json
from pathlib import Path

RULES = ("0", "0.5", "1", "5", "10", "60", "Borda", "MinMax")


def main():
    with gzip.open(Path(__file__).with_name("fusion.json.gz"), "rt") as f:
        data = json.load(f)
    print("Table 11. C@5 change from joint text scoring (percentage points)")
    print("Dataset   Graph       " + "".join(f"{k:>8}" for k in RULES))
    for dataset, rows in data.items():
        assert len(rows) == 1_000
        assert all(len(row) == len(RULES) for row in rows)
        assert all(len(c) == 4 and set(c) <= {0, 1} for row in rows for c in row)
        for i, order in ((0, "Question"), (2, "Pooled")):
            deltas = [sum(c[i + 1] - c[i] for c in col) / 10 for col in zip(*rows)]
            print(f"{dataset:10}{order:12}" + "".join(f"{d:8.2f}" for d in deltas))


if __name__ == "__main__":
    main()
