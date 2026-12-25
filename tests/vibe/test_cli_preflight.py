"""Check offline configuration validation and retained per-row failures."""
import json
import sys
from pathlib import Path

import pytest
from yuxirag import cli
from yuxirag.clients import Models
from yuxirag.extraction import parse_objects


def config(role):
    return {"base_url": "https://models.invalid/v1", "model": "test", "api_key_env": "FAKE_" + role.upper()}


@pytest.mark.parametrize("command,roles,options,missing", [
    ("extract", ["extractor"], ["--dataset", "musique", "--corpus", "unused"], "extractor"),
    ("index", ["embedding"], ["--graph", "unused"], "embedding"),
    ("retrieve", ["embedding", "reranker", "planner"],
     ["--dataset", "musique", "--graph", "unused", "--index", "unused", "--queries", "unused"], "planner"),
    ("answer", ["reader"], ["--retrieval", "unused"], "reader"),
])
def test_missing_key_fails_before_inputs_or_network(command, roles, options, missing, tmp_path, monkeypatch, capsys):
    models, output = tmp_path / "config.json", tmp_path / "records.jsonl"
    models.write_text(json.dumps({role: config(role) for role in roles}))
    for role in roles:
        monkeypatch.setenv(config(role)["api_key_env"], "private-test-value")
    monkeypatch.delenv(config(missing)["api_key_env"])
    monkeypatch.setattr(Models, "request", lambda *args: pytest.fail("Unexpected network request"))
    monkeypatch.setattr(sys, "argv", ["yuxirag", command, *options, "--models", str(models), "--output", str(output)])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert missing + ".api_key_env" in message
    assert "private-test-value" not in message
    assert not output.exists()


@pytest.mark.parametrize("field,value", [("model", ""), ("base_url", "bad"), ("timeout", 0)])
def test_invalid_service_setting_is_identified(tmp_path, field, value):
    models = Models({"reader": {**config("reader"), field: value}}, tmp_path / "log.jsonl")
    with pytest.raises(ValueError, match="reader." + field):
        models.validate(["reader"])


@pytest.mark.parametrize("stage", ["extract", "answer"])
def test_failed_batch_keeps_rows_and_exits_nonzero(stage, tmp_path, monkeypatch):
    role = "extractor" if stage == "extract" else "reader"
    models, source, output = tmp_path / "config.json", tmp_path / "input.json", tmp_path / "output.jsonl"
    models.write_text(json.dumps({role: config(role)}))
    monkeypatch.setenv(config(role)["api_key_env"], "dummy")
    if stage == "extract":
        directory = Path(__file__).resolve().parents[2] / "configs"
        source.write_text(json.dumps([{"text": "A"}, {"text": "B"}]))
        options = ["--dataset", "musique", "--corpus", str(source),
                   "--prompts", str(directory / "extraction_prompts.json"),
                   "--guidance", str(directory / "extraction_guidance.json")]
    else:
        source.write_text(json.dumps([{"success": True, "ids": list("abcde"), "texts": list("ABCDE"),
                                       "question": q} for q in ("A", "B")]))
        options = ["--retrieval", str(source)]

    def unavailable(*args, **kwargs):
        raise TimeoutError("offline")

    monkeypatch.setattr(Models, "request", unavailable)
    monkeypatch.setattr(sys, "argv", ["yuxirag", stage, *options, "--models", str(models), "--output", str(output)])
    with pytest.raises(SystemExit, match="No usable results"):
        cli.main()
    rows = cli.read(output)
    assert len(rows) == 2
    for row in rows:
        if stage == "extract":
            assert [e["error"] for e in row["errors"]] == ["TimeoutError"] * 4
        else:
            assert row["qa_error"] == "TimeoutError" and not row["qa_success"]


def test_classification_shapes_do_not_relax_extraction():
    route = {"intent_id": "one", "confidence": 0.5}
    assert parse_objects(json.dumps(route), classifier=True) == [route]
    assert parse_objects(json.dumps([[route]]), classifier=True, flatten=True) == [route]
    assert parse_objects(json.dumps([[route]]), classifier=True) == []
    assert parse_objects(json.dumps(route)) == []
