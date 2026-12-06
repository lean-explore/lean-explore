"""First-pass misses: the random audit, and the bound that allows for them.

The reviewer sees every flagged description and a random audit of the
unflagged ones. What it finds in the audit bounds how often the first pass
lets a wrong description through, and ``adjusted_upper`` adds that to an
arm's wrong-rate bound.
"""

from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from benchmarks.informalizer_v4.stats import upper_bound


def audit_summary(
    outcomes: Mapping[str, Mapping[str, Any]], gold_items: set[str], confidence: float
) -> dict[str, Any]:
    """What the reviewer found among unflagged descriptions it was sent at random."""
    model_items = [o for item, o in outcomes.items() if item not in gold_items]
    audited = [o for o in model_items if o["audited"]]
    wrong = sum(1 for o in audited if o["final"] == "wrong")
    not_faithful = sum(1 for o in audited if o["final"] in ("wrong", "incomplete"))
    return {
        "unflagged": sum(
            1 for o in model_items if o["first_pass"] and not o["flagged"]
        ),
        "audited": len(audited),
        "wrong_found": wrong,
        "not_faithful_found": not_faithful,
        "wrong_miss_rate_upper": upper_bound(wrong, len(audited), confidence)
        if audited
        else None,
        "not_faithful_miss_rate_upper": upper_bound(
            not_faithful, len(audited), confidence
        )
        if audited
        else None,
    }


def adjusted_upper(
    wrong: int,
    n: int,
    unflagged: tuple[int, int],
    audit: Mapping[str, Any],
    confidence: float,
) -> float | None:
    """Upper bound on the wrong rate that allows for first-pass misses.

    Take the reviewer's verdict as the truth, and let ``T`` mark a wrong
    description. Every flagged description and every audited unflagged one
    is reviewed, so the arm's wrong rate splits into what the run sees and
    what it cannot see::

        P(T) = P(T and reviewed) + P(unflagged and not audited) * q

    where ``q = P(T | unflagged)`` is the first pass's miss rate; the audit
    is drawn at random, so ``q`` is also the miss rate among unaudited
    unflagged descriptions. Over the ``n`` judged declarations of the main
    sample, ``w`` are wrong, ``u`` unflagged and ``a`` of those audited; the
    audit found ``m`` wrong among ``A`` audited descriptions. Then::

        upper = UB(w, n) + (u - a) / n * UB(m, A)

    with both exact bounds at confidence ``1 - (1 - c) / 2``, so they hold
    together at ``c`` (Bonferroni). ``u``, ``a`` and ``n`` all count the main
    sample of this arm only, so ``(u - a) / n`` is a share of the same
    declarations; it is a plug-in estimate of ``P(unflagged and not
    audited)``. The audit pools every arm, which assumes the first pass
    misses at the same rate in each.

    Args:
        wrong: ``w``.
        n: ``n``.
        unflagged: ``(u, a)``.
        audit: The pooled audit, with ``audited`` (``A``) and
            ``wrong_found`` (``m``).
        confidence: ``c``.

    Returns:
        The bound, or None without judged declarations or an audit.
    """
    if not n or not audit.get("audited"):
        return None
    split = 1 - (1 - confidence) / 2
    missed = upper_bound(audit["wrong_found"], audit["audited"], split)
    share = (unflagged[0] - unflagged[1]) / n
    return upper_bound(wrong, n, split) + share * missed


def unflagged_counts(
    assignments: Sequence[Mapping[str, Any]],
    outcomes: Mapping[str, Mapping[str, Any]],
    main: Collection[str],
) -> dict[str, tuple[int, int]]:
    """Unflagged descriptions of each arm's main sample, and how many were audited.

    Supplement declarations are left out: the rate they adjust is over the
    main sample only.
    """
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for row in assignments:
        outcome = outcomes.get(row["item"]) if row["item"] else None
        if (
            outcome
            and not row.get("gold")
            and row["name"] in main
            and outcome["first_pass"]
            and not outcome["flagged"]
        ):
            counts[row["arm"]][0] += 1
            counts[row["arm"]][1] += bool(outcome["audited"])
    return {arm: (unflagged, audited) for arm, (unflagged, audited) in counts.items()}
