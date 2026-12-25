"""Reproduce Table 5 retrieval and the fixed-pool graph-order check."""
import gzip
import hashlib
import json
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASETS = ("MuSiQue", "2Wiki", "HotpotQA")
ROWS = ("Initial  Question", "Initial  Joint", "Pooled   Question", "Pooled   Joint")
# Expected hashes cover full orders, including passages below rank five.
RANKINGS = {
    "selection.jsonl.gz": "100060f715f533ade08132bdb8154ee64589dcad8da73b338ae81bd63a66c817",
    "selection-hotpot.jsonl.gz": "d2559308bae3658d0a27fd29fab3cc11159fe86d4b2e2345160655bf85ce80d1",
}


def fuse(graph, text):
    """Use one-based ranks, equal weights and zero offset."""
    graph_rank = {p: i for i, p in enumerate(graph, 1)}
    text_rank = {p: i for i, p in enumerate(text, 1)}

    def key(p):
        g, t = graph_rank[p], text_rank[p]
        return -Fraction(g + t, 2 * g * t), t, g, p

    return sorted(graph, key=key)


def rankings(pools, scores):
    question = [q for q, _ in scores]
    joint = [(q + need) / 2 for q, need in scores]
    text, fused = [], []
    for pool in pools:
        for values in (question, joint):
            text.append(sorted(pool, key=lambda p: (-values[p], p)))
            # Stable sorting keeps the graph order when text scores tie.
            fused.append(fuse(pool, sorted(pool, key=lambda p: -values[p])))
    return text, fused


def replay():
    totals = [[[Fraction(), 0] for _ in range(8)] for _ in DATASETS]
    checks = [[0] * 6 for _ in DATASETS[:2]]
    # For the fixed pooled candidates, compare the two graph orders.
    complete_sets = [[set() for _ in range(7)] for _ in DATASETS[:2]]
    index = 0
    x0 = ROOT / "x0.jsonl.gz"
    assert hashlib.sha256(x0.read_bytes()).hexdigest() == "8dd176861cccfe12774f40605a252e30f80330cf60084f2e18899ae279c39d7d"
    with gzip.open(x0, "rt", encoding="ascii") as extra:
        for filename, expected in RANKINGS.items():
            digest = hashlib.sha256()
            with gzip.open(ROOT / filename, "rt", encoding="ascii") as source:
                for line in source:
                    ds, number, pools, scores, matches, n = json.loads(line)
                    assert (ds, number) == divmod(index, 1000) and n > 0
                    assert len(pools) == 2 and len(pools[0]) == len(pools[1]) >= 5
                    assert all(len(set(pool)) == len(pool) for pool in pools)
                    assert set().union(*pools) == set(range(len(scores)))
                    assert len(scores) == len(matches)
                    assert all(0 <= q <= 1 and 0 <= need <= 1 for q, need in scores)
                    assert all(0 <= h < n for row in matches for h in row)
                    text, fused = rankings(pools, scores)
                    # Preserve the archive's serialization order for hash verification.
                    orders = fused + [text[k] for k in (0, 2, 1, 3)]
                    payload = json.dumps([ds, number, orders], separators=(",", ":"))
                    digest.update((payload + "\n").encode("ascii"))

                    def hits(order):
                        return len({h for p in order[:5] for h in matches[p]})

                    for acc, order in zip(totals[ds], text + fused):
                        found = hits(order)
                        acc[0] += Fraction(found, n)
                        acc[1] += int(found == n)
                    if ds < 2:
                        d, i, initial_order = json.loads(next(extra))
                        assert (d, i) == (ds, number)
                        assert sorted(initial_order) == sorted(pools[1])
                        if len({h for p in pools[1] for h in matches[p]}) == n:
                            complete_sets[ds][6].add(i)
                        # Use passage IDs for text ties in every graph order.
                        for j, graph in enumerate([*pools, initial_order]):
                            for k, order in enumerate(text[:2] if j == 0 else text[2:]):
                                if hits(fuse(graph, order)) == n:
                                    checks[ds][2 * j + k] += 1
                                    complete_sets[ds][2 * j + k].add(i)
                    index += 1
            assert digest.hexdigest() == expected, f"Unexpected full rankings for {filename}"
        assert index == 3000 and next(extra, None) is None
    return totals, checks, complete_sets


def percent(total):
    # Each dataset has 1,000 questions. Keep exact fractions until display.
    value = Decimal(total.numerator) / Decimal(total.denominator) / 10
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def main():
    totals, checks, complete_sets = replay()
    print("Table 5 retrieval (%)")
    print("                               Text alone      Rank fusion")
    print("Dataset   Pool     Score         R@5     C@5     R@5     C@5")
    for name, rows in zip(DATASETS, totals):
        for label, text, fused in zip(ROWS, rows[:4], rows[4:]):
            print(f"{name:10}{label:19}" + "".join(f"{percent(x):8.2f}" for x in text + fused))

    print("\nTable 5. Joint minus Question in C@5 (percentage points)")
    print("                 Text alone           Rank fusion")
    print("Dataset       Initial    Pooled     Initial    Pooled")
    for index, (name, rows) in enumerate(zip(DATASETS, totals)):
        a, b, c, d, e, f, g, h = [value for _, value in rows]
        print(f"{name:10}{(b-a)/10:+11.2f}{(d-c)/10:+10.2f}{(f-e)/10:+12.2f}{(h-g)/10:+10.2f}")
        print(f"  Text alone, Joint, Pooled minus Initial {(d-b)/10:+.2f} points")
        if index < len(checks):
            # Difference across pools in the change plotted for each ranking rule.
            text_change = d - c - b + a
            x, y, u, v, _, _ = checks[index]
            print(f"  Fusion minus text contrast {(h-g-f+e-text_change)/10:+.2f} points"
                  f" (passage ID for text ties {(v-u-y+x-text_change)/10:+.2f} points)")

    print("\nFixed pooled candidates, passage ID for text ties, C@5 (%)")
    print("           Initial graph order   Pooled graph order")
    print("Dataset     Question     Joint    Question     Joint")
    for name, (_, _, u, v, x, y) in zip(DATASETS, checks):
        print(f"{name:10}{x/10:10.2f}{y/10:10.2f}{u/10:12.2f}{v/10:10.2f}")
        print(f"  Joint minus Question, initial order {(y-x)/10:+.2f} points,"
              f" pooled order {(v-u)/10:+.2f} points")
        print(f"  Pooled minus initial order, Joint {(v-y)/10:+.2f} points")


    print("\nFixed pooled candidates by membership in the budget comparison")
    print("Dataset       n   Initial Q   Initial J    Pooled Q    Pooled J")
    budget = json.loads((ROOT / "budget.json").read_text())
    for name, groups, key in zip(DATASETS, complete_sets, ("musique", "2wiki")):
        _, _, pq, pj, iq, ij, _ = groups
        sample = set(budget[key])
        assert len(sample) == 300 and sample <= set(range(1000))
        for ids in (sample, set(range(1000)) - sample):
            print(f"{name:10}{len(ids):5}" + "".join(
                f"{100*len(completed & ids)/len(ids):12.2f}" for completed in (iq, ij, pq, pj)))

    print("\nComplete pools where both question-only rankings omit a support")
    for name, groups in zip(DATASETS, complete_sets):
        _, _, pq, pj, iq, ij, pool = groups
        missed = pool - (pq | iq)
        assert (iq | ij | pq | pj) <= pool
        eligible = pool - iq
        graph = pq - iq
        text = ij - iq
        cells = (graph & text, graph - text, text - graph, eligible - (graph | text))
        assert sum(map(len, cells)) == len(eligible)
        print(f"{name}: complete pools {len(pool)}, start complete {len(iq)}, "
              f"start incomplete {len(eligible)}")
        print("  Both / graph only / text only / neither: ", *(len(x) for x in cells))
        print(f"  Graph completion: {len(graph)}/{len(eligible)} = "
              f"{100 * len(graph) / len(eligible):.2f}%, "
              f"among text completions: {100 * len(graph & text) / len(text):.2f}%")
        print(f"  Start complete, then incomplete: graph {len(iq-pq)}, text {len(iq-ij)}")
        print(f"{name}: initial order {len(missed & ij)}/{len(missed)}, "
              f"pooled order {len(missed & pj)}/{len(missed)}, "
              f"both {len(missed & ij & pj)}/{len(missed)}")
        print(f"Already complete with pooled order and question-only text: "
              f"{len((ij - iq) & pq)}/{len(ij - iq)}")


if __name__ == "__main__":
    main()
