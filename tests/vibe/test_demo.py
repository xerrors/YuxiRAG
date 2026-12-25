import json
from pathlib import Path
import runpy
import socket


def test_synthetic_demo_offline(monkeypatch, capsys):
    def reject_network(*args, **kwargs):
        raise AssertionError("The offline example tried to use the network")

    monkeypatch.setattr(socket.socket, "connect", reject_network)
    script = Path(__file__).resolve().parents[2] / "examples" / "offline.py"
    demo = runpy.run_path(str(script), run_name="__main__")
    result = json.loads(capsys.readouterr().out)
    assert result["synthetic"]
    assert result["passages"] == 5000
    assert result["method"] == "FULL_POOLED_D_RRF0"
    assert result["ppr_passes"] == 2
    assert 5 <= result["candidate_budget"] <= 10
    assert len(result["planning_evidence"]) == 5
    assert "Mira Vale designed Saffron Station." in result["planning_evidence"]
    assert "Saffron Station" in result["subqueries"][1]
    assert len(set(result["top_five"])) == 5
    assert result["answer"] == "Port Azure"
    assert result["retrieval_at_five"] == {"recall": 1.0, "complete": 1.0}
    assert result["qa"] == {"em": 1.0, "f1": 1.0}
    # Without either leg of the chain, the reader should abstain.
    for passage in result["top_five"]:
        assert demo["read_answer"]([passage]) == "INSUFFICIENT_EVIDENCE"
