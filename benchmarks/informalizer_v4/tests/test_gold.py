"""The gold seeds are complete and well formed."""

from collections import Counter

from benchmarks.informalizer_v4.gold import ERROR_TYPES, load_seeds, seed_packet


def test_forty_seeds_ten_per_error_type() -> None:
    """Each error type has ten seeds over distinct declarations."""
    seeds = load_seeds()
    assert len(seeds) == 40
    assert Counter(seed["error_type"] for seed in seeds) == dict.fromkeys(
        ERROR_TYPES, 10
    )
    assert len({seed["name"] for seed in seeds}) == 40


def test_descriptions_look_like_production_answers() -> None:
    """Both descriptions open with a bold title, as production's answers do."""
    for seed in load_seeds():
        for text in (seed["faithful"], seed["seeded"]):
            assert text.startswith("**") and ".** " in text


def test_packet_shows_signature_and_terms() -> None:
    """A seed's packet holds its signature and the terms it defines."""
    seed = next(s for s in load_seeds() if s.get("terms"))
    packet = seed_packet(seed)
    assert seed["signature"] in packet
    assert seed["terms"][0]["name"] in packet
