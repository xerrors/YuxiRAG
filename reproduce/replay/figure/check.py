"""Verify the token accounting in Table 9 and the call totals in Figure 3."""
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path


def main():
    data = json.loads(
        Path(__file__).with_name("feedback_quality_cost-data.json").read_bytes(),
        parse_float=Decimal,
    )
    print("Table 9 (%) and Figure 3. Token counts in thousands.")
    print("Dataset   Method       EM    F1    Retrieval calls / tokens   Answer   Total    All calls")
    for dataset in ("musique", "2wiki"):
        for method in ("IRCoT", "ChainRAG", "YuxiRAG"):
            values = data[dataset][method]
            n = values["N"]
            totals = values["totals"]
            assert n == totals["r_calls"] == 1000
            for prefix in ("q", "r"):
                assert totals[f"{prefix}_total"] == (
                    totals[f"{prefix}_prompt"] + totals[f"{prefix}_completion"]
                )
            assert totals["all_total"] == totals["q_total"] + totals["r_total"]
            shown = values["display"]
            for key in ("q_total", "r_total", "all_total"):
                k = Decimal(totals[key]) / (n * 1000)
                assert k.quantize(Decimal(".001"), rounding=ROUND_HALF_UP) == Decimal(shown[key + "_k"])
            calls = Decimal(totals["q_calls"]) / n
            assert calls == Decimal(shown["q_calls"])
            print(f"{dataset:10}{method:12}", shown["EM"], shown["F1"],
                  f"{calls:11.3f}", *(f"{shown[k]:>9}" for k in
                  ("q_total_k", "r_total_k", "all_total_k")), f"{1 + calls:9.3f}")


if __name__ == "__main__":
    main()
