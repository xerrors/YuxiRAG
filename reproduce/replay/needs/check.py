"""Aggregate archived retrieval outcomes. Python 3, standard library only."""
from fractions import Fraction
import gzip
import json
from pathlib import Path
from statistics import mean


def rates(rows):
    return '  '.join(f'{100 * float(mean(col)):.2f}%' for col in zip(*rows))


def report(name, rows):
    aggregation, paired, weights = [], [], []
    new = paired_questions = 0
    all_new, any_other = [], []
    for n, hits, additions, subset in rows:
        assert n > 0 and len(hits) == 4
        assert all(0 <= h <= n for h in hits + subset)
        aggregation.append([int(h == n) for h in hits])
        if subset:
            assert len(subset) == 4 and subset[0] == hits[1]
            weights.append([int(h == n) for h in subset])
        before = len(paired)
        new += len(additions)
        for full, question, pool, top in additions:
            all_new.append([question, full])
            assert len(pool) == len(top)
            assert set([full, question] + pool + top) <= {0, 1}
            # Group omissions by candidate membership, independently of top-five retention.
            if 0 in pool:
                js = [j for j, bit in enumerate(pool) if bit == 0]
                assert len(pool) >= 2
                own = Fraction(sum(top[j] for j in js), len(js))
                other = Fraction(sum(top[k] for j in js for k in range(len(top)) if k != j),
                                 len(js) * (len(top) - 1))
                any_other.append([own, other])
            if 0 in pool and 1 in pool:
                drop = [Fraction(sum(t for p, t in zip(pool, top) if p == x),
                                 pool.count(x)) for x in (0, 1)]
                paired.append([full, question] + drop)
        paired_questions += int(len(paired) > before)
    assert len(rows) == 1000 and len(weights) == (0 if name == 'HotpotQA' else 300)
    print(name)
    print(f'  Aggregation C@5 (n={len(rows)}): Q / Max / Mean / ListRRF   {rates(aggregation)}')
    print('  All new supports, retention: Q / full  ', rates(all_new))
    print(f'  Paired / new supports: {len(paired)}/{new} ({paired_questions} paired questions)')
    print('  Paired retention: full / Q / omit corresponding / omit control  ', rates(paired))
    print(f'  Equal mean retention for the two omission types: {sum(a == b for _, _, a, b in paired)}/{len(paired)}')
    print(f'  Omit corresponding / any other (n={len(any_other)}): {rates(any_other)}')
    if weights:
        print(f'  Weighting C@5 (n={len(weights)}): fixed / source / mean / rotated   {rates(weights)}')


if __name__ == '__main__':
    with gzip.open(Path(__file__).with_name('data.json.gz'), 'rt', encoding='utf8') as f:
        data = json.load(f)
    for dataset in ('MuSiQue', '2Wiki', 'HotpotQA'):
        report(dataset, data[dataset])
