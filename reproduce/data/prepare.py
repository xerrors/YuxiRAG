"""Verify HippoRAG2 data, then separate retrieval inputs from evaluation labels."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

REVISION = "5ec05b38deecc3318bb432c69865959c56058990"
BASE = f"https://huggingface.co/datasets/osunlp/HippoRAG_2/resolve/{REVISION}"
with Path(__file__).with_name("checksums.tsv").open(encoding="utf-8") as stream:
    MANIFEST = {row["dataset"]: row for row in csv.DictReader(stream, delimiter="\t")}


def inputs(path, expected, download):
    missing = not path.exists()
    if missing and download:
        with urlopen(f"{BASE}/{path.name}", timeout=120) as response:
            raw = response.read()
    else:
        raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}. Check the release revision and file bytes.")
    if missing:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write(raw)
    return json.loads(raw)


def split(dataset, rows, question_digest):
    """Use the fixed manifest order. No answer or support field enters the query file."""
    queries, labels = [], {}
    for i, row in enumerate(rows):
        question = row["question"]
        if dataset == "nq_rear":
            key = f"nq_rear:{i:04d}:{question_digest}:{sha256(question.encode()).hexdigest()}"
        elif dataset == "popqa":
            key = f"popqa:{row['id']}"
        else:
            key = str(row["id" if dataset == "musique" else "_id"])
        if key in labels or not key or not question.strip():
            raise ValueError(f"Duplicate ID or empty required field at row {i}")
        queries.append({"id": key, "question": question})
        labels[key] = {**row, "id": key}
    if dataset in {"musique", "2wikimultihopqa"}:
        queries.sort(key=lambda row: sha256(row["id"].encode()).digest())
    return queries, [labels[q["id"]] for q in queries]


def jsonl(rows):
    return "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows).encode()


def prepare(dataset, source, output, download=False):
    expected = MANIFEST[dataset]
    corpus = inputs(source / f"{dataset}_corpus.json", expected["corpus_sha256"], download)
    rows = inputs(source / f"{dataset}.json", expected["questions_sha256"], download)
    if (len(rows) != 1000 or len(corpus) != int(expected["corpus_rows"])
            or len({p["text"] for p in corpus}) != int(expected["unique_bodies"])):
        raise ValueError(f"Unexpected dataset size for {dataset}")
    queries, references = split(dataset, rows, expected["questions_sha256"])
    encoded = jsonl(queries)
    if sha256(encoded).hexdigest() != expected["queries_jsonl_sha256"]:
        raise ValueError(f"Unexpected question manifest for {dataset}")
    dest = output / dataset
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "queries.jsonl").write_bytes(encoded)
    (dest / "references.jsonl").write_bytes(jsonl(references))
    print(f"{dataset} verified, {len(queries)} queries written to {dest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=[*MANIFEST, "all"], required=True)
    parser.add_argument("--source", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/ready"))
    parser.add_argument("--download", action="store_true", help="Fetch missing pinned files from Hugging Face")
    args = parser.parse_args()
    for name in MANIFEST if args.dataset == "all" else [args.dataset]:
        prepare(name, args.source, args.output, args.download)


if __name__ == "__main__":
    main()
