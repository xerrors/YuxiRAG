"""Frozen Explore prompt and parser (2–4 demands)."""

import json
import re
from typing import Any


def parse_subqueries(content: str, original: str) -> list[str]:
    text = content.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        payload = json.loads(match.group(0)) if match else {}
    values = payload.get("subqueries", []) if isinstance(payload, dict) else []
    cleaned: list[str] = []
    for value in values:
        query = str(value).strip()
        if query and query not in cleaned:
            cleaned.append(query)
    if len(cleaned) < 2:
        return [original] * 2
    return cleaned[:4]


def _decomposition_messages(query: str, top5: list[dict[str, Any]]) -> list[dict[str, str]]:
    context = "\n\n".join(
        f"Passage {index + 1}: {result['text'][:1200]}" for index, result in enumerate(top5)
    )
    return [
        {
            "role": "system",
            "content": (
                "Decompose a complex multi-hop question into 2 to 4 concrete atomic retrieval queries. "
                "Use the retrieved passages to identify and instantiate likely intermediate bridge entities. "
                "Each subquery should target one evidence passage. Do not invent unsupported facts, do not "
                "answer the final question, and do not leave #1, [Entity], 'that person', or 'that city' when "
                "the passages give a concrete name. Return strict JSON only: "
                '{"subqueries": ["...", "..."]}.'
            ),
        },
        {"role": "user", "content": f"Original question: {query}\n\nRetrieved passages:\n{context}"},
    ]


def parse_plan(content, original):
    try:
        return parse_subqueries(content, original)
    except (ValueError, TypeError, AttributeError):
        return [original] * 2


planning_messages = _decomposition_messages
