"""Regenerate the fixed benchmark rows in Tables 2, 3 and 8 from anonymous marks."""
import csv
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
import gzip
import json
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent
FIELDS = ("R5", "C5", "EM", "F1")
MULTIHOP = ("musique", "2wiki", "hotpot")
FACTOID = ("nq_rear", "popqa")


def read(path):
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    return json.loads(data, parse_float=Decimal)


def display(dataset, label, rows, reference=None):
    assert len(rows) == 1_000
    assert all(len(row) == 4 and all(0 <= x <= 1 for x in row) for row in rows)
    # Restore the support fractions before averaging. A stored float such as
    # 0.3333333333333333 can put an exact half-cent below the rounding boundary.
    recall = [Fraction(r[0]).limit_denominator(1000) for r in rows]
    assert all(abs(float(x) - float(r[0])) < 1e-12 for x, r in zip(recall, rows))
    value = 100 * mean(recall)
    scores = [Decimal(value.numerator) / value.denominator]
    scores.extend(100 * mean(Decimal(r[i]) for r in rows) for i in (1, 2, 3))
    if reference is not None:
        for k, value in zip(FIELDS, scores):
            assert abs(value - Decimal(reference[k + "_pct"])) < Decimal("1e-8")
    print(f"{dataset:10}{label:22}", *(
        v.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP) for v in scores
    ))


def main():
    marks = read(ROOT / "marks.json.gz")
    reader = read(ROOT / "metrics.json")
    print("Table 2 (%)                     R@5   C@5   EM    F1")
    with (ROOT / "systems.csv").open(newline="", encoding="utf-8") as f:
        for ref in csv.DictReader(f):
            ds = ref["dataset"]
            method = ref["method"] + "_" + ref["order"]
            if method == "YuxiRAG_Joint":
                rows = [[row["D"][field] for field in FIELDS] for row in reader[ds]]
            else:
                rows = marks[ds][method]
            display(ds, method, rows, ref)

    print("\nTable 3 (%)                     R@5   C@5   EM    F1")
    for ds in FACTOID:
        for method in ("Dense", "Initial_BGE", "YuxiRAG"):
            display(ds, method, marks[ds][method])

    print("\nTable 8 (%)                     R@5   C@5   EM    F1")
    for ds in MULTIHOP:
        for method in ("Dense", "HippoRAG2", "PropRAG", "HGRAG", "LinearRAG"):
            if ds == "hotpot" and method == "Dense":
                continue
            display(ds, method, marks[ds][method + "_BGE"])


if __name__ == "__main__":
    main()
