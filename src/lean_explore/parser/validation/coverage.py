"""Coverage of the declarations an index should hold, by name.

Usage:
    python3 coverage.py RANGES.jsonl PARSER.jsonl SOURCE_ROOT [--json OUT]
        [--misses DIR]

RANGES.jsonl comes from DumpFacts.lean, which adds the flags `matcher` and `projfn` to
the format of DumpRanges.lean. PARSER.jsonl comes from `lean-source --root SOURCE_ROOT`.

A constant is indexable when doc-gen4 renders it and LeanExplore keeps it:

* it has a declaration range;
* its name is not internal (`Name.isInternalDetail`, which covers private names);
* it is not an auxiliary recursor, a `noConfusion` declaration, a recursor or a
  matcher;
* it is not a field or parent projection of a structure, nor a constructor, which
  doc-gen4 lists on the page of their type without rendering them;
* it is not a `toFoo` declaration whose source lines are those of another indexable
  constant, which LeanExplore drops as a duplicate of its structure.

Recall counts the indexable constants whose fully qualified name the parser emits in the
same module; the exact column counts only names not marked approximate. Precision counts
the parser's names in modules of the reference that are constants of the environment;
fields, constructors, parent projections and `example`s are left out, since they are not
indexed. It is reported per source of the name and per confidence: exact, approximate,
or approximate with low confidence.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re

from compare import Sources, classify, norm, user_name

ATTRIBUTES = (
    "to_additive",
    "to_dual",
    "simps",
    "simps!",
    "reassoc",
    "elementwise",
    "mk_iff",
    "ext",
    "higher_order",
    "to_fun",
)
NOT_INDEXED_KINDS = {
    "field",
    "constructor",
    "parent_projection",
    "example",
    "proof_wanted",
}
EXCLUDED_FLAGS = {"internal", "auxrec", "noconf", "matcher", "projfn"}


def confidence(p: dict) -> str:
    """How sure the parser is of a name: exact, approximate, or approximate and low."""
    if not p["approximate"]:
        return "exact"
    return "approximate, low" if p.get("low_confidence") else "approximate"


def indexable(refs: list[dict]) -> list[dict]:
    """Return the reference constants that the index should hold."""
    kept = [
        r
        for r in refs
        if "r" in r
        and r["k"] not in ("rec", "ctor")
        and not EXCLUDED_FLAGS & set(r["f"])
    ]
    lines = collections.Counter((r["m"], r["r"][0], r["r"][2]) for r in kept)

    def duplicate(r: dict) -> bool:
        short = user_name(r["n"]).rsplit(".", 1)[-1]
        is_to = len(short) > 2 and short.startswith("to") and short[2].isupper()
        return is_to and lines[(r["m"], r["r"][0], r["r"][2])] > 1

    return [r for r in kept if not duplicate(r)]


def attribute_at(src: Sources, r: dict) -> str | None:
    """The attribute whose name starts the constant's range, if any."""
    lines = src.lines(r["m"])
    if lines is None or r["r"][0] > len(lines):
        return None
    match = re.match(r"([A-Za-z_]+!?)", lines[r["r"][0] - 1][r["r"][1] :])
    return match.group(1) if match and match.group(1) in ATTRIBUTES else None


def category(r: dict, src: Sources, anonymous: set[tuple[str, str]]) -> str:
    """The category an indexable constant is reported under."""
    name = norm(user_name(r["n"]))
    if (r["m"], name) in anonymous:
        return "anonymous instance"
    prefix = name
    while "." in prefix:
        prefix = prefix.rsplit(".", 1)[0]
        if (r["m"], prefix) in anonymous:
            return "inside anonymous instance"
    kind = classify(r, src)
    if kind == "generated-attribute":
        attribute = attribute_at(src, r)
        return f"attribute {attribute}" if attribute else "attribute, other"
    if kind in ("declaration", "declaration-short"):
        return "instance" if "inst" in r["f"] else "declaration"
    return "other generated"


def main() -> int:
    """Print recall and precision of the parser's names over the indexable constants."""
    ap = argparse.ArgumentParser()
    ap.add_argument("ranges")
    ap.add_argument("parser")
    ap.add_argument("root")
    ap.add_argument("--prefix", default="Mathlib")
    ap.add_argument("--json", dest="json_path")
    ap.add_argument("--misses", help="Write the missed constants per category here")
    args = ap.parse_args()

    src = Sources(args.root)
    refs = [json.loads(line) for line in open(args.ranges, encoding="utf-8")]
    refs = [r for r in refs if r["m"].startswith(args.prefix)]
    parsed = [json.loads(line) for line in open(args.parser, encoding="utf-8")]

    ref_modules = {r["m"] for r in refs}
    env_names = {(r["m"], norm(user_name(r["n"]))) for r in refs}
    # Anonymous instances are found by position: their range starts where the parser's
    # instance does and their selection is the keyword.
    anonymous_at = {
        (p["module"], p["range"][1], p["range"][2])
        for p in parsed
        if p["kind"] == "instance"
        and src.text(p["module"], [p["selection"][i] for i in (1, 2, 4, 5)])
        == "instance"
    }
    anonymous = {
        (r["m"], norm(user_name(r["n"])))
        for r in refs
        if "r" in r
        and "inst" in r["f"]
        and (r["m"], r["r"][0], r["r"][1]) in anonymous_at
    }

    emitted: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    for p in parsed:
        if p["name"] is not None:
            emitted[(p["module"], norm(p["name"]))].append(p)

    wanted = indexable(refs)
    total = collections.Counter()
    found = collections.Counter()
    found_exact = collections.Counter()
    misses: dict[str, list[dict]] = collections.defaultdict(list)
    for r in wanted:
        cat = category(r, src, anonymous)
        total[cat] += 1
        records = emitted.get((r["m"], norm(user_name(r["n"]))))
        if records:
            found[cat] += 1
            found_exact[cat] += any(not p["approximate"] for p in records)
        else:
            misses[cat].append(r)

    wanted_names = {(r["m"], norm(user_name(r["n"]))) for r in wanted}
    emitted_total = collections.Counter()
    emitted_ok = collections.Counter()
    emitted_indexable = collections.Counter()
    false_positives: dict[str, list[dict]] = collections.defaultdict(list)
    for p in parsed:
        if (
            p["name"] is None
            or p["kind"] in NOT_INDEXED_KINDS
            or p["module"] not in ref_modules
        ):
            continue
        anonymous_name = (
            p["kind"] == "instance"
            and (p["module"], p["range"][1], p["range"][2]) in anonymous_at
        )
        if anonymous_name:
            source = "anonymous instance"
        elif p["origin"]:
            source = f"attribute {p['origin']}"
        elif p["generated"]:
            source = "other generated"
        else:
            source = "authored"
        key = f"{source} ({confidence(p)})"
        name = (p["module"], norm(p["name"]))
        emitted_total[key] += 1
        if name in env_names:
            emitted_ok[key] += 1
            emitted_indexable[key] += name in wanted_names
        else:
            false_positives[key].append(p)

    modules = len(ref_modules)
    print(f"indexable constants {len(wanted)} of {len(refs)} in {modules} modules")
    print(f"{'category':32} {'indexable':>9} {'found':>9} {'recall':>8} {'exact':>8}")
    for cat, count in total.most_common():
        print(
            f"{cat:32} {count:9d} {found[cat]:9d} {found[cat] / count:8.2%}"
            f" {found_exact[cat] / count:8.2%}"
        )
    all_found = sum(found.values())
    all_exact = sum(found_exact.values())
    print(
        f"{'all':32} {len(wanted):9d} {all_found:9d} {all_found / len(wanted):8.2%}"
        f" {all_exact / len(wanted):8.2%}"
    )
    print()
    columns = ("emitted", "in env", "precision", "indexable")
    print(f"{'parser names':32} " + " ".join(f"{c:>9}" for c in columns))
    for key, count in sorted(emitted_total.items()):
        ok = emitted_ok[key]
        print(
            f"{key:32} {count:9d} {ok:9d} {ok / count:9.2%} {emitted_indexable[key]:9d}"
        )
    ok, count = sum(emitted_ok.values()), sum(emitted_total.values())
    print(f"{'all':32} {count:9d} {ok:9d} {ok / count:9.2%}")

    if args.json_path:
        metrics = {
            "reference_file": args.ranges,
            "parser_file": args.parser,
            "indexable": len(wanted),
            "found": all_found,
            "found_exact": all_exact,
            "categories": {
                cat: {
                    "indexable": total[cat],
                    "found": found[cat],
                    "found_exact": found_exact[cat],
                }
                for cat in total
            },
            "emitted": {
                key: {
                    "emitted": emitted_total[key],
                    "in_environment": emitted_ok[key],
                    "indexable": emitted_indexable[key],
                }
                for key in emitted_total
            },
        }
        with open(args.json_path, "w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=2)
            handle.write("\n")
    if args.misses:
        os.makedirs(args.misses, exist_ok=True)
        with open(
            os.path.join(args.misses, "missed.jsonl"), "w", encoding="utf-8"
        ) as f:
            for cat, rs in sorted(misses.items(), key=lambda kv: -len(kv[1])):
                for r in rs:
                    f.write(
                        json.dumps({"category": cat, **r}, ensure_ascii=False) + "\n"
                    )
        with open(os.path.join(args.misses, "wrong.jsonl"), "w", encoding="utf-8") as f:
            for key, ps in sorted(false_positives.items(), key=lambda kv: -len(kv[1])):
                for p in ps:
                    row = {"category": key, "module": p["module"], "name": p["name"]}
                    row["range"] = p["range"]
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
