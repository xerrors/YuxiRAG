"""Synthetic input checks for the standalone benchmark preparation script."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

import pytest

prepare = runpy.run_path(str(Path(__file__).resolve().parents[2] / "reproduce/data/prepare.py"))


@pytest.mark.parametrize("dataset,key", [("musique", "id"), ("2wikimultihopqa", "_id")])
def test_order_and_label_isolation(dataset, key):
    rows = [{key: ch, "question": "Look up " + ch, "answer": "Private " + ch,
             "paragraphs": [{"is_supporting": True}], "question_decomposition": ["private"]}
            for ch in "abc"]
    queries, refs = prepare["split"](dataset, rows, "unused")
    assert [q["id"] for q in queries] == ["c", "b", "a"]
    assert [r["id"] for r in refs] == [q["id"] for q in queries]
    assert all(set(q) == {"id", "question"} for q in queries)
    assert all(r["answer"] == "Private " + q["id"] for q, r in zip(queries, refs, strict=True))


def test_file_order_and_identifiers():
    rows = [{"_id": ch, "question": ch} for ch in "abc"]
    assert [q["id"] for q in prepare["split"]("hotpotqa", rows, "unused")[0]] == list("abc")
    nq, _ = prepare["split"]("nq_rear", [{"question": "é  ?"}], "frozen")
    assert nq[0]["id"] == "nq_rear:0000:frozen:" + sha256("é  ?".encode()).hexdigest()
    pop, _ = prepare["split"]("popqa", [{"id": 42, "question": "Who?"}], "unused")
    assert pop[0]["id"] == "popqa:42"


def test_duplicate_queries_fail():
    with pytest.raises(ValueError, match="Duplicate"):
        prepare["split"]("musique", [{"id": "x", "question": "example"}] * 2, "unused")


def test_offline_preparation_and_integrity(tmp_path, monkeypatch):
    rows = [{"_id": str(i), "question": str(i), "answer": "hidden"} for i in range(1000)]
    corpus = [{"text": "example"}] * 2
    q = tmp_path / "hotpotqa.json"
    c = tmp_path / "hotpotqa_corpus.json"
    q.write_text(json.dumps(rows))
    c.write_text(json.dumps(corpus))
    only = [{"id": r["_id"], "question": r["question"]} for r in rows]
    monkeypatch.setitem(prepare["MANIFEST"], "hotpotqa", {
        "questions_sha256": sha256(q.read_bytes()).hexdigest(),
        "corpus_sha256": sha256(c.read_bytes()).hexdigest(),
        "queries_jsonl_sha256": sha256(prepare["jsonl"](only)).hexdigest(),
        "corpus_rows": "2", "unique_bodies": "1",
    })
    output = tmp_path / "ready"
    prepare["prepare"]("hotpotqa", tmp_path, output)
    result = output / "hotpotqa"
    assert (result / "queries.jsonl").read_bytes() == prepare["jsonl"](only)
    assert len((result / "references.jsonl").read_text().splitlines()) == 1000
    with pytest.raises(FileExistsError):
        prepare["prepare"]("hotpotqa", tmp_path, output)
    c.write_text("[]")
    with pytest.raises(ValueError, match="SHA-256"):
        prepare["prepare"]("hotpotqa", tmp_path, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
