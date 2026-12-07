"""Markdown tables for the terminal and the report."""

from collections.abc import Mapping, Sequence
from typing import Any

Column = tuple[str, str, str]
"""Key, header and format specification of one column."""

GENERATION_COLUMNS: tuple[Column, ...] = (
    ("arm", "arm", ""),
    ("calls", "calls", ",.0f"),
    ("generated", "generated", ",.0f"),
    ("graded", "graded", ",.0f"),
    ("prompt_tokens", "prompt tok", ",.0f"),
    ("visible_tokens", "visible tok", ",.0f"),
    ("reasoning_tokens", "reasoning tok", ",.0f"),
    ("input_usd", "input $", ",.2f"),
    ("visible_usd", "visible $", ",.2f"),
    ("reasoning_usd", "reasoning $", ",.2f"),
    ("total_usd", "total $", ",.2f"),
)

GRADING_COLUMNS: tuple[Column, ...] = (
    ("stage", "stage", ""),
    ("calls", "calls", ",.0f"),
    ("prompt_tokens", "prompt tok", ",.0f"),
    ("visible_tokens", "visible tok", ",.0f"),
    ("reasoning_tokens", "reasoning tok", ",.0f"),
    ("input_usd", "input $", ",.2f"),
    ("visible_usd", "visible $", ",.2f"),
    ("reasoning_usd", "reasoning $", ",.2f"),
    ("total_usd", "total $", ",.2f"),
)


PRICE_COLUMNS: tuple[Column, ...] = (
    ("account", "account", ""),
    ("provider", "provider", ""),
    ("effort", "effort", ""),
    ("price", "price entry", ""),
    ("billing", "billing", ""),
    ("input", "input $/M", ",.4f"),
    ("output", "output $/M", ",.4f"),
)

CAP_COLUMNS: tuple[Column, ...] = (
    ("account", "account", ""),
    ("estimate_usd", "estimate $", ",.2f"),
    ("reasoning_usd", "of which reasoning $", ",.2f"),
    ("output_cap", "output cap tok", ",d"),
    ("reservation_usd", "largest request $", ",.4f"),
    ("cap_usd", "cap $", ",.2f"),
)


def cell(value: Any, spec: str) -> str:
    """Format one value; empty for None."""
    if value is None:
        return ""
    if spec and isinstance(value, int | float):
        return format(value, spec)
    return str(value)


def table(rows: Sequence[Mapping[str, Any]], columns: Sequence[Column]) -> str:
    """Render rows as a Markdown table."""
    lines = [
        "| " + " | ".join(header for _, header, _ in columns) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ]
    for row in rows:
        lines.append(
            "| " + " | ".join(cell(row.get(k), spec) for k, _, spec in columns) + " |"
        )
    return "\n".join(lines)


def cap_rows(estimate: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Estimate, reasoning share and spending cap of every account, and a total."""
    generation, grading = estimate["generation"], estimate["grading"]
    reserved = estimate.get("reservations", {})
    rows = []
    for account, cap in estimate["plan"]["caps"].items():
        stage = account.removeprefix("grading:")
        source = (
            grading[stage] if account.startswith("grading:") else generation[account]
        )
        rows.append(
            {
                "account": account,
                "estimate_usd": source["total_usd"],
                "reasoning_usd": source["reasoning_usd"],
                **reserved.get(account, {}),
                "cap_usd": cap,
            }
        )
    rows.append(
        {
            "account": "run",
            "estimate_usd": sum(row["estimate_usd"] for row in rows),
            "reasoning_usd": sum(row["reasoning_usd"] for row in rows),
            "cap_usd": estimate["plan"]["overall_cap"],
        }
    )
    return rows


def grading_rows(estimate: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Rows of a grading estimate, one per stage and a total."""
    return [
        {"stage": stage, **estimate[stage]}
        for stage in ("first_pass", "reviewer", "total")
        if stage in estimate
    ]
