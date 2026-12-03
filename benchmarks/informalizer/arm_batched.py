"""Batch independent production prompts while sharing their instructions once.

Every record keeps the current arm's complete declaration payload, including
its statement, docstring and ordered dependency descriptions. Only the shared
instructions and response envelope change. This preserves per-declaration inputs;
it does not establish mathematical correctness of generated declarations.
"""

import argparse
import asyncio
import json
import logging
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from benchmarks.informalizer.arm_current import declaration_request, require_parser
from benchmarks.informalizer.client import (
    Journal,
    ModelSettings,
    Request,
    add_model_arguments,
    model_settings,
    prompt_digest,
    run_requests,
)
from benchmarks.informalizer.dry_run import (
    add_dry_run_arguments,
    token_counter,
    write_estimate,
)
from benchmarks.informalizer.inputs import (
    atomic_write_text,
    load_targets,
    published_descriptions,
    write_jsonl,
)
from lean_explore.extract.informalize.pipeline import PROMPT_PATH

logger = logging.getLogger(__name__)
PAYLOAD_MARKER = "**Declaration Name:**"
DEFAULT_BATCH_ITEMS = 8
DEFAULT_MAX_PROMPT_TOKENS = 6000
DEFAULT_MAX_OUTPUT_TOKENS = 16384
PROMPT_VERSIONS = ("v2", "v3-text", "v3")
V3_PROMPT_PATH = Path(__file__).parent / "prompts" / "batch_v3.txt"


def shared_instructions(prompt_version: str = "v2") -> str:
    """Return the selected independent-record prompt without changing v2."""
    if prompt_version not in PROMPT_VERSIONS:
        raise ValueError(f"Unknown prompt version: {prompt_version}")
    if prompt_version in {"v3-text", "v3"}:
        instructions = V3_PROMPT_PATH.read_text(encoding="utf-8")
        if prompt_version == "v3-text":
            body, marker, _ = instructions.partition("Return exactly one JSON object.")
            if not marker:
                raise ValueError("V3 prompt has no response contract")
            return body + (
                "Return exactly one JSON object. Its keys are the exact requested "
                "declaration names. Each value is one string in the format "
                "**Informal title.** Complete informal statement. Use null only for "
                "an insufficient record. Return every requested name once. No other "
                "keys, code fences or text outside the object. Escape quotes, "
                "newlines and LaTeX backslashes as JSON requires. The per-record "
                "Informal English Description label introduces the task, not a "
                "different output format.\n\nIndependent declaration records:\n"
            )
        return instructions
    prefix, marker, _ = PROMPT_PATH.read_text(encoding="utf-8").partition(
        PAYLOAD_MARKER
    )
    if not marker:
        raise ValueError("Production prompt has no declaration payload marker")
    instructions = prefix.format(name="the name in the current record")
    return (
        instructions.rstrip()
        + "\n\n"
        + (
            "Apply those instructions independently to each record below. Each payload "
            "is the complete input for one declaration. Do not borrow hypotheses, "
            "definitions, notation or descriptions from another record. Write a "
            "standalone description that states the applicable assumptions, objects "
            "and conclusion; do not refer to previous descriptions. Preserve the "
            "mathematical distinctions, formulas and standard terms needed to "
            "identify the statement.\n\n"
            "Response envelope: return exactly one JSON object. Its keys must be "
            "the exact record names, and each value must be a string containing "
            "that declaration's **informal name.** informal description. The JSON "
            "envelope replaces the single-declaration output envelope above. "
            "Return every requested name exactly once, with no additional keys, "
            "headings, Markdown fences, metadata or text outside the object. "
            "Escape newlines, quotes and LaTeX backslashes as JSON requires.\n\n"
            "Independent declaration records:\n"
        )
    )


def declaration_payload(request: Request) -> str:
    """Keep the production prompt's declaration-specific suffix verbatim."""
    prefix, marker, _ = PROMPT_PATH.read_text(encoding="utf-8").partition(
        PAYLOAD_MARKER
    )
    name = request.key.split(":", 1)[-1]
    formatted_prefix = prefix.format(name=name)
    if not marker or not request.prompt.startswith(formatted_prefix + marker):
        raise ValueError("Request does not match the production prompt prefix")
    return request.prompt[len(formatted_prefix) :]


def render_batch(requests: list[Request], prompt_version: str = "v2") -> str:
    """Quote complete payloads so records and names have clear boundaries."""
    records = [
        {"name": r.key.removeprefix("declaration:"), "payload": declaration_payload(r)}
        for r in requests
    ]
    return shared_instructions(prompt_version) + json.dumps(
        records, ensure_ascii=False, indent=2
    )


class _ObjectPairs(list):
    """Distinguish JSON objects from arrays while preserving duplicate keys."""


def structured_description(value: object) -> str:
    """Validate one v3 record and render its title consistently."""
    if not isinstance(value, _ObjectPairs) or len(value) != 2:
        raise ValueError("Expected title and statement")
    fields = dict(value)
    if set(fields) != {"title", "statement"}:
        raise ValueError("Expected unique title and statement fields")
    if any(not isinstance(v, str) or not v.strip() for v in fields.values()):
        raise ValueError("Title and statement must be nonempty strings")
    title, statement = fields["title"].strip(), fields["statement"].strip()
    if "\n" in title or "\r" in title:
        raise ValueError("Title must be one line")
    if title.startswith("**") and title.endswith("**"):
        title = title[2:-2].strip()
    title = title.removesuffix(".").strip()
    if not title:
        raise ValueError("Title must not be empty")
    return f"**{title}.** {statement}"


def expected_value(description: str, prompt_version: str) -> str | dict:
    """Estimate response tokens from the published text in the chosen envelope."""
    if prompt_version != "v3":
        return description
    match = re.fullmatch(r"\*\*(.+?)\*\*\s*(.*)", description, flags=re.DOTALL)
    if match:
        return {"title": match[1].removesuffix("."), "statement": match[2]}
    return {"title": "Mathematical statement", "statement": description}


def parse_response(
    content: str,
    names: tuple[str, ...],
    diagnostics: list[dict] | None = None,
    prompt_version: str = "v2",
) -> dict[str, str]:
    """Keep unique exact-name descriptions; leave invalid fields to fallback."""
    if prompt_version not in PROMPT_VERSIONS:
        raise ValueError(f"Unknown prompt version: {prompt_version}")
    try:
        parsed = json.loads(content, object_pairs_hook=_ObjectPairs)
    except (ValueError, TypeError) as error:
        raise ValueError("Response must be a valid JSON object") from error
    if not isinstance(parsed, _ObjectPairs):
        raise ValueError("Response must be a JSON object")
    counts = {}
    for name, _ in parsed:
        counts[name] = counts.get(name, 0) + 1
    result = {}
    for name, value in parsed:
        reason = None
        if name not in names:
            reason = "unrequested-name"
        elif counts[name] != 1:
            reason = "duplicate-name"
        elif prompt_version == "v3":
            try:
                value = structured_description(value)
            except ValueError:
                reason = "invalid-structured-description"
        if reason is None and not isinstance(value, str):
            reason = "nonstring-description"
        elif reason is None and not value.strip():
            reason = "blank-description"
        elif reason is None:
            try:
                value.encode("utf-8")
            except UnicodeEncodeError:
                reason = "invalid-unicode"
        if reason is None:
            result[name] = value.strip()
        elif diagnostics is not None:
            # ASCII escapes also make malformed model keys safe to serialize.
            diagnostics.append({"name": ascii(name), "reason": reason})
    return result


def accepts_response(
    content: str, names: tuple[str, ...], prompt_version: str = "v2"
) -> bool:
    """Accept useful partial replies while leaving missing names to fallback."""
    try:
        return bool(parse_response(content, names, prompt_version=prompt_version))
    except ValueError:
        return False


@dataclass(frozen=True)
class Batch:
    """A bounded request and its exact declaration allowlist."""

    request: Request
    names: tuple[str, ...]
    input_tokens: int


@dataclass(frozen=True)
class Plan:
    """Batches, oversized single requests and the unchanged baseline prompts."""

    batches: list[Batch]
    fallbacks: list[Request]
    current: dict[str, Request]
    prompt_version: str = "v2"
    batch_attempts: int = 2


def build_plan(
    targets: list[dict],
    descriptions: dict[str, str],
    batch_items: int = DEFAULT_BATCH_ITEMS,
    max_prompt_tokens: int = DEFAULT_MAX_PROMPT_TOKENS,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    count: Callable[[str], int] | None = None,
    prompt_version: str = "v2",
    batch_attempts: int = 2,
) -> Plan:
    """Pack deterministic module-local groups using the full rendered prompt."""
    if prompt_version not in PROMPT_VERSIONS:
        raise ValueError(f"Unknown prompt version: {prompt_version}")
    if type(batch_attempts) is not int or batch_attempts not in (1, 2):
        raise ValueError("batch_attempts must be 1 or 2")
    if min(batch_items, max_prompt_tokens, max_output_tokens) < 1:
        raise ValueError("Batch sizes and token budgets must be positive")
    if not targets:
        raise ValueError("No target declarations to describe")
    if len({t["name"] for t in targets}) != len(targets):
        raise ValueError("Duplicate target names")
    count = count or token_counter(None)
    current = {}
    batches = []
    fallbacks = []
    pending: list[Request] = []

    def flush() -> None:
        if not pending:
            return
        names = tuple(r.key.removeprefix("declaration:") for r in pending)
        prompt = render_batch(pending, prompt_version)
        request = Request(
            key=f"batch:{pending[0].module}:{len(batches):06d}",
            kind="batch",
            module=pending[0].module,
            prompt=prompt,
            json_output=True,
            max_tokens=max_output_tokens,
            accept=lambda content, allowed=names: accepts_response(
                content, allowed, prompt_version
            ),
        )
        batches.append(Batch(request, names, count(prompt)))
        pending.clear()

    for index, target in enumerate(
        sorted(targets, key=lambda t: (t["module"], t["name"]))
    ):
        request = declaration_request(target, index, descriptions, "declaration")
        current[target["name"]] = request
        if pending and (
            pending[0].module != request.module
            or len(pending) >= batch_items
            or count(render_batch(pending + [request], prompt_version))
            > max_prompt_tokens
        ):
            flush()
        if count(render_batch([request], prompt_version)) > max_prompt_tokens:
            fallbacks.append(
                replace(request, key="fallback:" + target["name"], kind="fallback")
            )
        else:
            pending.append(request)
    flush()
    return Plan(batches, fallbacks, current, prompt_version, batch_attempts)


def plan_manifest(plan: Plan, arguments: argparse.Namespace) -> dict:
    """Describe the packing inputs and settings needed for a safe resume."""
    return {
        "version": 2 if plan.prompt_version == "v2" else 3,
        **(
            {"prompt_version": plan.prompt_version}
            if plan.prompt_version != "v2"
            else {}
        ),
        **({"batch_attempts": plan.batch_attempts} if plan.batch_attempts != 2 else {}),
        "batch_items": arguments.batch_items,
        "max_prompt_tokens": arguments.max_prompt_tokens,
        "max_output_tokens": arguments.max_output_tokens,
        "tokenizer": arguments.tokenizer or "3.2 characters per token",
        "batches": [
            {
                "key": b.request.key,
                "names": list(b.names),
                "input_tokens": b.input_tokens,
                "prompt_sha256": prompt_digest(b.request.prompt),
            }
            for b in plan.batches
        ],
        "oversized": [r.key for r in plan.fallbacks],
        "baseline_prompts": {
            name: prompt_digest(request.prompt)
            for name, request in plan.current.items()
        },
    }


def validate_plan(out: Path, manifest: dict) -> None:
    """Check an existing packing plan without writing to the run directory."""
    path = out / "plan.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Batch plan changed; use a new run directory")
    elif (out / "journal.jsonl").exists():
        raise ValueError("Journal has no batch plan; use a new run directory")


def bind_plan(out: Path, manifest: dict) -> None:
    """Prevent a resumed directory from mixing different packing plans."""
    validate_plan(out, manifest)
    path = out / "plan.json"
    if not path.exists():
        atomic_write_text(path, json.dumps(manifest, indent=2) + "\n")


def load_reuse(directory: Path | None, settings: ModelSettings) -> Journal | None:
    """Open a baseline read-only after checking all model settings."""
    if directory is None:
        return None
    if not (directory / "journal.jsonl").is_file():
        raise ValueError("Reused baseline journal does not exist")
    journal = Journal(directory / "journal.jsonl")
    path = journal.path.with_suffix(".settings.json")
    try:
        if not path.exists():
            raise ValueError("Missing settings")
        journal.validate_settings(settings)
    except ValueError as error:
        raise ValueError(
            "Reused baseline must have identical saved model settings"
        ) from error
    return journal


def validate_reused(
    plan: Plan,
    out: Path,
    settings: ModelSettings,
    reuse: Journal | None,
    reusable: dict[str, dict | None],
) -> set[str]:
    """Verify every published reused answer before allowing new calls."""
    previous_reuse = out / "reused.jsonl"
    earlier_reused = set()
    if previous_reuse.exists():
        for line in previous_reuse.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            name = record["name"]
            if (
                reuse is None
                or record["journal"] != str(reuse.path)
                or name not in reusable
                or reusable[name] is None
                or ModelSettings(**record["settings"]) != settings
                or record.get("content_sha256")
                != prompt_digest(reusable[name]["content"])
                or record["prompt_sha256"] != prompt_digest(plan.current[name].prompt)
            ):
                raise ValueError(
                    "Resuming reused answers requires the same verified baseline"
                )
            earlier_reused.add(name)
    return earlier_reused


def validate_run(
    plan: Plan,
    out: Path,
    manifest: dict,
    settings: ModelSettings,
    reuse: Journal | None,
) -> None:
    """Validate the real destination and reuse source without writing or calling."""
    validate_plan(out, manifest)
    Journal(out / "journal.jsonl").validate_settings(settings)
    reusable = {
        name: reuse.answered(r) if reuse else None for name, r in plan.current.items()
    }
    validate_reused(plan, out, settings, reuse, reusable)
    logger.info(
        "Verified baseline reuse: %d / %d declarations",
        sum(record is not None for record in reusable.values()),
        len(reusable),
    )


async def generate(
    plan: Plan,
    out: Path,
    settings: ModelSettings,
    concurrency: int,
    reuse: Journal | None = None,
) -> dict:
    """Assemble batches, then request only missing or oversized declarations."""
    journal = Journal(out / "journal.jsonl")
    journal.bind(settings)
    prior_fallbacks = {
        name: journal.answered(replace(r, key="fallback:" + name, kind="fallback"))
        for name, r in plan.current.items()
    }
    reusable = {
        name: reuse.answered(r) if reuse else None for name, r in plan.current.items()
    }
    earlier_reused = validate_reused(plan, out, settings, reuse, reusable)
    batch_requests = [
        b.request
        for b in plan.batches
        if not all(
            prior_fallbacks[n] is not None or n in earlier_reused for n in b.names
        )
    ]
    retry_options = (
        {"max_attempts": plan.batch_attempts} if plan.batch_attempts != 2 else {}
    )
    await run_requests(batch_requests, settings, journal, concurrency, **retry_options)
    descriptions: dict[str, dict] = {}
    response_diagnostics = []
    for batch in plan.batches:
        record = journal.answered(batch.request)
        raw_record = journal.records.get(batch.request.key)
        if raw_record is None or not isinstance(raw_record.get("content"), str):
            continue
        diagnostics = []
        try:
            parsed = parse_response(
                raw_record["content"], batch.names, diagnostics, plan.prompt_version
            )
        except ValueError:
            parsed = {}
            diagnostics.append({"reason": "malformed-json-object"})
        response_diagnostics.extend(
            {"key": batch.request.key, **entry} for entry in diagnostics
        )
        if record is None:
            continue
        for name, text in parsed.items():
            descriptions[name] = {"name": name, "description": text, "route": "model"}
    missing = [name for name in plan.current if name not in descriptions]
    fallback_requests = []
    reused = []
    for name in missing:
        original = plan.current[name]
        if prior_fallbacks[name] is not None:
            descriptions[name] = {
                "name": name,
                "description": prior_fallbacks[name]["content"].strip(),
                "route": "fallback",
            }
            continue
        record = reusable[name]
        if record is not None:
            descriptions[name] = {
                "name": name,
                "description": record["content"].strip(),
                "route": "reused-current",
            }
            reused.append(
                {
                    "name": name,
                    "journal": str(reuse.path),
                    "key": record["key"],
                    "prompt_sha256": record["prompt_sha256"],
                    "settings": asdict(settings),
                    "content_sha256": prompt_digest(record["content"]),
                }
            )
        else:
            fallback_requests.append(
                replace(original, key="fallback:" + name, kind="fallback")
            )
    await run_requests(fallback_requests, settings, journal, concurrency)
    for request in fallback_requests:
        record = journal.answered(request)
        if record is not None:
            name = request.key.removeprefix("fallback:")
            descriptions[name] = {
                "name": name,
                "description": record["content"].strip(),
                "route": "fallback",
            }
    write_jsonl(out / "reused.jsonl", reused)
    write_jsonl(
        out / "descriptions.jsonl", (descriptions[n] for n in sorted(descriptions))
    )
    write_jsonl(out / "response-diagnostics.jsonl", response_diagnostics)
    remaining = sorted(set(plan.current) - descriptions.keys())
    write_jsonl(out / "missing.jsonl", ({"name": n} for n in remaining))
    summary = {
        "targets": len(plan.current),
        "described": len(descriptions),
        "batches": len(plan.batches),
        "oversized": len(plan.fallbacks),
        "missing_after_batches": len(missing),
        "fallback_requests": len(fallback_requests),
        "reused_current": len(reused),
        "response_diagnostics": len(response_diagnostics),
        "missing": len(remaining),
        "reuse_cost_note": "Baseline reuse is not a new API call or new cost.",
    }
    atomic_write_text(out / "summary.json", json.dumps(summary, indent=2) + "\n")
    return summary


def _arguments() -> argparse.Namespace:
    """Read the generation, packing and dry-run options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--batch-items",
        type=int,
        default=None,
        help="declarations per request; v2 defaults to 8, v3 to 4",
    )
    parser.add_argument("--prompt-version", choices=PROMPT_VERSIONS, default="v2")
    parser.add_argument(
        "--max-prompt-tokens", type=int, default=DEFAULT_MAX_PROMPT_TOKENS
    )
    parser.add_argument(
        "--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS
    )
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument(
        "--batch-attempts",
        type=int,
        choices=(1, 2),
        default=2,
        help="attempts per batch; 1 sends failures directly to individual fallback",
    )
    parser.add_argument("--reuse-current", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    add_model_arguments(parser)
    add_dry_run_arguments(parser)
    return parser.parse_args()


def main() -> None:
    """Prepare or execute the independent batched arm with full coverage checks."""
    arguments = _arguments()
    prompt_version = getattr(arguments, "prompt_version", "v2")
    if arguments.batch_items is None:
        arguments.batch_items = DEFAULT_BATCH_ITEMS if prompt_version == "v2" else 4
    if arguments.concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    require_parser()
    targets = load_targets(arguments.inputs)
    plan = build_plan(
        targets,
        published_descriptions(arguments.inputs),
        arguments.batch_items,
        arguments.max_prompt_tokens,
        arguments.max_output_tokens,
        token_counter(arguments.tokenizer),
        prompt_version=prompt_version,
        batch_attempts=getattr(arguments, "batch_attempts", 2),
    )
    settings = model_settings(arguments)
    reuse = load_reuse(arguments.reuse_current, settings)
    manifest = plan_manifest(plan, arguments)
    validate_run(plan, arguments.out, manifest, settings, reuse)
    if getattr(arguments, "validate_only", False):
        return
    arguments.out.mkdir(parents=True, exist_ok=True)
    bind_plan(arguments.out, manifest)
    requests = [b.request for b in plan.batches] + plan.fallbacks
    write_jsonl(
        arguments.out / "prompts.jsonl",
        ({"key": r.key, "prompt": r.prompt} for r in requests),
    )
    if arguments.dry_run:
        published = {t["name"]: t["published"] or "" for t in targets}
        expected = {
            b.request.key: json.dumps(
                {n: expected_value(published[n], prompt_version) for n in b.names},
                ensure_ascii=False,
            )
            for b in plan.batches
        }
        expected.update(
            {r.key: published[r.key.removeprefix("fallback:")] for r in plan.fallbacks}
        )
        write_estimate(arguments, requests, expected, arguments.out / "estimate.json")
        return
    summary = asyncio.run(
        generate(
            plan,
            arguments.out,
            settings,
            arguments.concurrency,
            reuse,
        )
    )
    logger.info("Batched generation: %s", summary)
    if summary["missing"]:
        raise SystemExit("Generation incomplete; rerun the same command to retry.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
