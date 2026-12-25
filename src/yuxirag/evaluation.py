"""Deterministic per-query evaluation; gold is never a retrieval input."""

import json
import re
import string
from collections import Counter


def split_answer(answer):
    if "Answer:" in answer:
        return answer.split("Answer:")[-1].strip()
    if "answer:" in answer:
        return answer.split("answer:")[-1].strip()
    for line in answer.strip().split("\n"):
        line = line.strip()
        if line and not line.startswith(("Context:", "Question:", "Thought:")):
            return line
    return answer.strip()


def normalize_answer(text):
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def answer_metrics(prediction, gold_answers, *, success=True):
    if not gold_answers or any(not isinstance(answer, str) for answer in gold_answers):
        raise ValueError("Gold answers must be a nonempty list of strings")
    if not success:
        return {"em": 0.0, "f1": 0.0}
    predicted = normalize_answer(split_answer(prediction)).split()
    em, f1 = 0.0, 0.0
    for answer in dict.fromkeys(gold_answers):
        gold = normalize_answer(answer).split()
        em = max(em, float(predicted == gold))
        overlap = sum((Counter(predicted) & Counter(gold)).values())
        if overlap:
            precision, recall = overlap / len(predicted), overlap / len(gold)
            f1 = max(f1, 2 * precision * recall / (precision + recall))
    return {"em": em, "f1": f1}


def retrieval_metrics(texts, support_texts):
    texts, supports = list(texts), list(dict.fromkeys(support_texts))
    if any(not isinstance(t, str) or not t for t in texts + supports):
        raise ValueError("Support and retrieved texts must be nonempty strings")
    if not supports:
        return {"recall": 0.0, "complete": 0.0}
    hits = sum(any(support in text or text in support for text in texts) for support in supports)
    return {"recall": hits / len(supports), "complete": float(hits == len(supports))}


def answers(sample, dataset):
    """Use the released answer inventory, including parsed PopQA aliases."""
    if dataset in ('popqa', 'nq_rear'):
        values = sample['possible_answers' if dataset == 'popqa' else 'reference']
        if isinstance(values, str):
            values = json.loads(values)
    else:
        value = sample.get('answer', sample.get('gold_ans'))
        values = value if isinstance(value, list) else [value]
        values = [*values, *sample.get('answer_aliases', [])]
    if not isinstance(values, list) or any(not isinstance(x, str) for x in values):
        raise ValueError('Expected a list of reference answer strings')
    result = list(dict.fromkeys(x for x in values if x.strip()))
    if not result:
        raise ValueError('Missing reference answers')
    return result


def supports(sample, dataset, corpus=None):
    """Return unique support texts. Verified HotpotQA bodies become IDs at scoring."""
    if dataset == 'hotpotqa':
        pairs = []
        for title, idx in sample['supporting_facts']:
            entries = [s for t, s in sample['context'] if t == title]
            if len(entries) != 1 or not isinstance(entries[0], list):
                raise ValueError('Missing or ambiguous HotpotQA support title')
            if type(idx) is not int or not 0 <= idx < len(entries[0]):
                raise ValueError('Invalid HotpotQA support sentence index')
            pairs.append((title, ''.join(entries[0])))
    elif dataset == '2wikimultihopqa':
        titles = {t for t, _ in sample['supporting_facts']}
        pairs = [(t, ' '.join(s)) for t, s in sample['context'] if t in titles]
    else:
        paragraphs = sample['contexts' if dataset == 'nq_rear' else 'paragraphs']
        pairs = [(p['title'], p.get('text', p.get('paragraph_text')))
                 for p in paragraphs if p['is_supporting']]
    if not pairs or any(not body for _, body in pairs):
        raise ValueError('Missing supporting evidence')
    if dataset in ('hotpotqa', 'nq_rear', 'popqa'):
        if corpus is None or any(pair not in corpus for pair in pairs):
            raise ValueError('A support title and full paragraph must match the corpus exactly')
        return list(dict.fromkeys(body for _, body in pairs))
    return list(dict.fromkeys(title + '\n' + body for title, body in pairs))
