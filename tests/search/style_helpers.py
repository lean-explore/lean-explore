"""Helpers of the search style tests: fake models, engines and reference features."""

import asyncio
import json
import math
import shutil
import threading
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from lean_explore.models import Declaration
from lean_explore.search.deciders import (
    Decision,
)
from lean_explore.search.engine import SearchEngine
from lean_explore.search.query_forms import FORMS, classify
from lean_explore.search.text_index import (
    SOURCE_CHARS,
    DeclarationText,
    kind_of,
    statement,
    title,
    tokens,
)
from lean_explore.search.tree_ranker import FEATURES
from tests.search.conftest import (
    FakeEmbeddingClient,
    FakeRerankerClient,
    SearchData,
)

ENVIRONMENT = (
    "LEAN_EXPLORE_RANKING",
    "LEAN_EXPLORE_TEXT_INDEX",
    "LEAN_EXPLORE_TREE_MODEL",
    "LEAN_EXPLORE_TREE_DENSE_DEPTH",
    "JEV_OPENROUTER_API_KEY",
    "OPENROUTER_API_KEY",
    "LEAN_EXPLORE_JEV_MODEL",
    "LEAN_EXPLORE_JEV_TIMEOUT",
    "LEAN_EXPLORE_JEV_TOP_N",
)


QUERIES = (
    "Nat.add",
    "adding two naturals in either order gives one sum",
    "prime divides product",
    "hash map insert",
    "∀ a b : ℕ, a + b = b + a",
    "List.map length",
)


def _rows(search_data: SearchData) -> list[DeclarationText]:
    """Every fixture declaration as the text index reads it."""
    engine = create_engine(search_data.db_url.replace("+aiosqlite", ""))
    with Session(engine) as session:
        rows = [
            DeclarationText(
                id=d.id,
                name=d.name,
                module=d.module,
                docstring=d.docstring,
                source_text=d.source_text,
                informalization=d.informalization,
                dependencies=d.dependencies,
            )
            for d in session.scalars(select(Declaration).order_by(Declaration.id))
        ]
    engine.dispose()
    return rows


class FakeDecider:
    """A decider that reverses its candidates, or fails with a given status."""

    name = "jev"

    def __init__(self, top_n: int = 3, status: str = "ok", reason=None, scores=None):
        """Configure the answer."""
        self.top_n = top_n
        self.status = status
        self.reason = reason
        self.scores = scores
        self.calls: list[tuple[str, list[str]]] = []

    def available(self):
        """Why the decider cannot run, if set."""
        return self.reason

    async def decide(self, query, candidates):
        """Score later candidates higher, so the head comes back reversed."""
        self.calls.append((query, [c.name for c in candidates]))
        if self.status != "ok":
            return Decision(scores=None, status=self.status, latency_ms=3.0)
        scores = self.scores or [float(i) for i in range(len(candidates))]
        return Decision(scores=scores, status="ok", latency_ms=3.0, cost=0.0001)


def _replace(row: DeclarationText, **changes) -> DeclarationText:
    """A copy of a row with some fields changed."""
    import dataclasses

    return dataclasses.replace(row, **changes)


class RaisingDecider:
    """A decider that breaks its contract and raises."""

    name = "jev"
    top_n = 3

    def available(self):
        """It claims to be able to run."""
        return None

    async def decide(self, query, candidates):
        """Fail the way a buggy provider client would."""
        raise AttributeError("'list' object has no attribute 'get'")


def _engine(search_data, tree_files=None, decider=None, **options) -> SearchEngine:
    """A SearchEngine over the fixture with fake models."""
    if tree_files is not None:
        options.setdefault("text_index_path", tree_files / "text_index")
        options.setdefault("tree_model_path", tree_files / "tree_ranker.txt")
    return SearchEngine(
        db_url=search_data.db_url,
        embedding_client=FakeEmbeddingClient(),
        reranker_client=FakeRerankerClient(),
        data_directory=search_data.directory,
        deciders={"jev": decider} if decider else None,
        **options,
    )


def tree_files_model(directory: Path) -> Path:
    """A directory with a copy of the session's small tree model."""
    shutil.copy(tree_files_model.source / "tree_ranker.txt", directory)
    return directory


async def _names(engine: SearchEngine, query: str, **options) -> list[str]:
    """Search with depths that fit the small dataset; return names."""
    results = await engine.search(query, **{"bm25_k": 20, **options})
    return [result.name for result in results]


def _reference_corpus(rows):
    """How often each name is a dependency, and the idf of a token."""
    bags = []
    dependents: Counter = Counter()
    for row in rows:
        bag = Counter()
        for token in [*tokens(row.name), row.name.lower()]:
            bag[token] += 3
        bag.update(tokens(row.docstring or ""))
        bag.update(tokens((row.source_text or "")[:SOURCE_CHARS]))
        bags.append(bag)
        try:
            for dependency in __import__("json").loads(row.dependencies or "[]"):
                dependents[dependency] += 1
        except ValueError:
            pass
    present = Counter(token for bag in bags for token in bag)

    def idf_of(token):
        if token not in present:
            return 0.0
        return math.log(1 + (len(bags) - present[token] + 0.5) / (present[token] + 0.5))

    return dependents, idf_of


def _reference_query(query, channels, rows, idf_of):
    """Everything the feature loop needs that is the same for every candidate."""
    q = SimpleNamespace()
    q.packages = sorted({(row.module or "").split(".")[0] for row in rows})
    q.depth = channels.depth
    q.query_tokens = tokens(query)
    q.qset = set(q.query_tokens) | {part.lower() for part in query.split()}
    q.qwords = set(q.query_tokens)
    q.dense = set(channels.dense_positions.tolist())
    q.drank = {d: r for r, d in enumerate(channels.dense_positions.tolist())}
    q.bm = dict(zip(channels.text_positions.tolist(), channels.text_scores.tolist()))
    q.brank = {d: r for r, d in enumerate(channels.text_positions.tolist())}
    q.nm = channels.name_scores
    q.nrank = {d: r for r, d in enumerate(sorted(q.nm, key=lambda d: -q.nm[d]))}
    q.qidf = sum(idf_of(t) for t in q.qset) or 1.0
    q.ql = query.strip().lower()
    q.qlen = max(len(q.qset), 1)
    q.form = FORMS.index(classify(query))
    q.symbols = sum(ch in "⊢∀∃→↔≤≥≠∈∉⊆∑∏λ:=()" for ch in query) / max(len(query), 1)
    q.miss_n, q.miss_s = len(q.nm) + 1, q.depth + 1
    return q


def _reference_text_row(x, j, d, q, row, similarity, dependents, idf_of):
    """Columns 0-21 of one candidate."""
    low = row.name.lower()
    parts = set(tokens(row.name))
    st = set(tokens(statement(row.source_text)[:SOURCE_CHARS]))
    dr, br = q.drank.get(d, q.depth), q.brank.get(d, q.depth)
    x[j, :16] = (
        float(similarity),
        dr,
        d in q.dense,
        q.bm.get(d, 0.0),
        br,
        d in q.bm,
        1 / (60 + dr) + 1 / (60 + br),
        low == q.ql,
        low.rsplit(".", 1)[-1] == q.ql,
        len(q.qset & parts) / q.qlen,
        len(q.qset & parts) / max(len(parts), 1),
        q.ql in low,
        len(q.qset & st) / q.qlen,
        sum(idf_of(t) for t in q.qset & st) / q.qidf,
        len(q.qset & set(tokens(row.informalization or ""))) / q.qlen,
        len(q.qset & set(tokens(row.docstring or ""))) / q.qlen,
    )
    x[j, 16:22] = (
        row.name.count("."),
        len(statement(row.source_text)),
        len(row.informalization or ""),
        bool(row.docstring),
        kind_of(row.source_text),
        math.log1p(dependents.get(row.name, 0)),
    )


def _reference_channel_row(x, j, d, q, row):
    """Columns 26-29 and 36-40 of one candidate."""
    row_title = title(row.informalization)
    ts = set(tokens(row_title))
    both = len(q.qwords & ts)
    dr, nr = q.drank.get(d, q.depth), q.nrank.get(d)
    x[j, 26:30] = (
        row_title == q.ql.strip(" .?"),
        both / max(len(q.qwords), 1),
        both / max(len(ts), 1),
        len(ts),
    )
    x[j, 36:40] = (
        q.nm.get(d, 0.0),
        nr if nr is not None else q.depth,
        nr is not None,
        1 / ((nr + 1) if nr is not None else q.miss_n)
        + 1 / ((dr + 1) if d in q.dense else q.miss_s),
    )
    x[j, 40] = q.packages.index((row.module or "").split(".")[0])


def _reference_features(query, channels, positions, similarities, rows):
    """The offline training code's feature loop, written out per candidate."""
    dependents, idf_of = _reference_corpus(rows)
    q = _reference_query(query, channels, rows, idf_of)
    x = np.zeros((len(positions), len(FEATURES)), dtype=np.float32)
    for j, d in enumerate(positions.tolist()):
        row = rows[d]
        _reference_text_row(x, j, d, q, row, similarities[j], dependents, idf_of)
        _reference_channel_row(x, j, d, q, row)
    x[:, 22:26] = (len(q.query_tokens), len(query), q.symbols, q.form)
    sim, b25 = x[:, 0], x[:, 3]
    top = np.sort(sim)[::-1]
    tenth = top[min(9, len(top) - 1)]
    x[:, 30] = sim - top[0]
    x[:, 31] = sim - tenth
    x[:, 32] = (sim - sim.mean()) / (sim.std() + 1e-6)
    x[:, 33] = b25 / (b25.max() + 1e-6)
    x[:, 34] = top[0] - tenth
    x[:, 35] = np.log1p(x[:, 1])
    return x


def _declaration(i: int) -> Declaration:
    return Declaration(
        id=i,
        name=f"Decl{i}",
        module="Mathlib.Test",
        source_text=f"/-- doc -/\ntheorem Decl{i} : x = x := rfl",
        informalization=f"**Decl {i}.** Description {i}.",
    )


class CountingTransport(httpx.AsyncBaseTransport):
    """A transport that answers every request and counts what happens to it."""

    def __init__(self):
        """Nothing has happened yet."""
        self.requests = 0
        self.closes = 0
        self.threads: set[str] = set()

    async def handle_async_request(self, request):
        """Answer as Jev would."""
        self.requests += 1
        self.threads.add(threading.current_thread().name)
        response = _answer(request)
        return httpx.Response(200, content=response.content)

    async def aclose(self):
        """Count the close."""
        self.closes += 1


def _answer(request: httpx.Request, cost: float = 0.0002) -> httpx.Response:

    body = json.loads(request.content)
    answers = {key: {"noul": 1.0 / (1 + int(key[1:]))} for key in body["questions"]}
    return httpx.Response(200, json={"answers": answers, "usage": {"cost": cost}})


async def _longest_pause(work) -> float:
    """Run ``work`` and return the longest the event loop went without a turn."""
    longest = 0.0
    done = False

    async def tick():
        nonlocal longest
        last = time.perf_counter()
        while not done:
            await asyncio.sleep(0.005)
            now = time.perf_counter()
            longest = max(longest, now - last)
            last = now

    ticker = asyncio.ensure_future(tick())
    await asyncio.sleep(0.02)
    try:
        await work
    finally:
        done = True
        await ticker
    return longest
