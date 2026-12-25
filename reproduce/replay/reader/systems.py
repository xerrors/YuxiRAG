"""Check Table 2 and reproduce its paired comparisons from archived marks."""
from collections import defaultdict
import csv
import json
from math import fsum
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
FIELDS = ("R5", "C5", "EM", "F1")


def rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def key(r):
    return r["dataset"], r["method"], r["order"]


def main():
    scores = json.loads((ROOT / "metrics.json").read_text())
    systems = {key(r): r for r in rows("systems.csv")}
    assert len(systems) == 31
    pairs = defaultdict(list)
    for r in rows("external_questions.csv"):
        pairs[key(r)].append(r)
    print("Selected Table 2 comparisons (percentage points)")
    checked = set()
    assert len(pairs) == 4
    for r in rows("external_paired.csv"):
        arm = key(r)
        ds, field = arm[0], r["metric"]
        assert field in FIELDS and (arm, field) not in checked
        checked.add((arm, field))
        controls = pairs[arm]
        assert len(controls) == int(r["questions"]) == 1000
        ids = [int(row["item"]) for row in controls]
        assert sorted(ids) == list(range(1000))
        left = [scores[ds][i]["D"][field] for i in ids]
        right = [float(row[field]) for row in controls]
        for col, marks in ((arm, right), ((ds, "YuxiRAG", "Joint"), left)):
            mean_pct = 100 * fsum(marks) / len(marks)
            assert abs(mean_pct - float(systems[col][field+"_pct"])) < 1e-8
        delta = [a-b for a,b in zip(left, right)]
        observed = 100 * fsum(delta) / len(delta)
        assert abs(observed - float(r["difference_pp"])) < 0.0000051
        print(" ".join(arm), field, f"{observed:+.5f} pp")
        if "--percentiles" in sys.argv:
            import numpy as np
            rng = np.random.default_rng(20261223)
            x = np.asarray(delta)
            means = np.concatenate([x[rng.integers(0, len(x), size=(500, len(x)))].mean(axis=1)
                                    for _ in range(20)])
            for q, label in ((.025, "bootstrap_p025_pp"), (.975, "bootstrap_p975_pp")):
                assert abs(100 * np.quantile(means, q) - float(r[label])) < 0.0000051
    assert len(checked) == 16
    print("All selected comparisons verified.")


if __name__ == "__main__":
    main()
