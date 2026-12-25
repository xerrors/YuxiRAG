"""Reproduce the propagation and same-question controls from anonymous outcomes."""
import gzip
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import mean


def percent(value):
    return f"{(100 * Decimal(value)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)}%"


def propagation(rows, question_only):
    assert len(question_only) == 1000
    assert all(len(r) == 4 and set(r) <= {0, 1} for r in question_only)
    assert len(rows) == 1000
    for m, pooled, interleaved in rows:
        assert 2 <= m <= 4 and len(pooled) == len(interleaved) == 7
        assert all(0 <= x <= 1 for x in pooled + interleaved)
        assert pooled[6] in (0, 1) and interleaved[6] in (0, 1)
    print("Table 10     Solves     C@D   Text Q  Text J  Fused Q  Fused J   EM      F1")
    extra = []
    for col, arm in [(2, "Interleaved"), (1, "Pooled")]:
        solves = 1 if col == 1 else mean(row[0] for row in rows)
        scores = [percent(mean(v)) for v in zip(*(row[col] for row in rows))]
        rd, cd, r5, c5, em, f1, text = scores
        q_text, q_fused = (percent(mean(r[i] for r in question_only))
                           for i in (2 * col - 2, 2 * col - 1))
        print(f"{arm:<12} {solves:.3f}  {cd:>6}  {q_text:>6}  {text:>6}  "
              f"{q_fused:>7}  {c5:>7}  {em:>6}  {f1:>6}")
        extra.append(f"{arm} {rd} / {r5}")
    print("Additional recall (R@D / fused R@5)   " + "    ".join(extra))


def retention(rows):
    paired = []
    for pool, new, n_shared, shared in rows:
        assert 2 <= len(pool) == len(new) == len(shared) <= 4
        assert set(pool + new) <= {0, 1}
        assert all(0 <= x <= n_shared for x in shared)
        if n_shared and set(pool) == {0, 1}:
            paired.append([
                mean(Decimal(v) / n for flag, v in zip(pool, values) if flag == group)
                for values, n in [(new, 1), (shared, n_shared)]
                for group in (0, 1)
            ])
    print("Table 14   paired   new (j, k)      shared (j, k)")
    print(f"           {len(paired):>6}   " + "  ".join(percent(mean(v)) for v in zip(*paired)))


if __name__ == "__main__":
    with gzip.open(Path(__file__).with_name("data.json.gz"), "rt", encoding="utf8") as fp:
        data = json.load(fp, parse_float=Decimal)
    for dataset, records in data.items():
        print(dataset)
        propagation(records["questions"], records["question_only"])
        retention(records["supports"])
