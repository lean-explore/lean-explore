"""Small databases, exports and configuration for the benchmark tests."""

import asyncio
import json
import os
import shutil
import socket
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine

from benchmarks.informalizer_v4.config import CONFIG_DIRECTORY
from lean_explore.models.search_db import Base

Declaration = tuple[str, str, str | None]
"""Name, source, and the attribute that generated it."""


def _order_lemma(index: int) -> Declaration:
    """One of twenty plain lemmas."""
    name = f"Demo.Order.lemma{index}"
    return (
        name,
        f"lemma {name} (a b : ℕ) (h : a ≤ b) : a ≤ b + {index} := by omega",
        None,
    )


MODULES: dict[str, list[Declaration]] = {
    "Demo.Algebra": [
        ("mul_one'", "theorem mul_one' (a : M) : a * 1 = a := by simp", None),
        (
            "add_zero'",
            "@[to_additive] theorem mul_one' (a : M) : a * 1 = a := by simp",
            "to_additive",
        ),
        ("Demo.double", "def Demo.double (n : ℕ) : ℕ := 2 * n", None),
        ("Demo.double_apply", "@[simps] def Demo.double (n : ℕ) : ℕ := 2 * n", "simps"),
        ("Demo.instMulNat", "instance : Mul ℕ := ⟨Nat.mul⟩", None),
        ("Demo.le_refl'", "theorem Demo.le_refl' (a : α) : a ≤ a := le_rfl", None),
        ("Demo.refl_le", "alias Demo.refl_le := Demo.le_refl'", "alias"),
        ("Demo.Point", "structure Demo.Point where\n  x : ℕ\n  y : ℕ", None),
        (
            "Demo.Point.swap",
            "def Demo.Point.swap (p : Demo.Point) : Demo.Point := ⟨p.y, p.x⟩",
            None,
        ),
        (
            "Demo.swap_swap",
            "theorem Demo.swap_swap (p : Demo.Point) : p.swap.swap = p := rfl",
            None,
        ),
    ],
    "Demo.Order": [_order_lemma(index) for index in range(20)],
    "Demo.Category": [
        (
            "Demo.comp_id'",
            "theorem Demo.comp_id' (f : X ⟶ Y) : f ≫ 𝟙 Y = f := by simp",
            None,
        ),
        (
            "Demo.comp_id'_assoc",
            "@[reassoc] theorem Demo.comp_id' (f : X ⟶ Y) : f ≫ 𝟙 Y = f",
            "reassoc",
        ),
        ("Demo.iso_def", "def Demo.iso_def : Nat := 3", None),
    ],
}
"""Declarations by module: name, source, and the attribute that generated it."""

NOTES = {
    "to_additive": "`add_zero'` is not written in the source. It is generated from "
    "`mul_one'`, the declaration shown, by the attribute `to_additive`: its additive "
    "version.",
    "simps": "`Demo.double_apply` is not written in the source. It is generated from "
    "`Demo.double`, the declaration shown, by the attribute `simps`: a simp lemma.",
    "reassoc": "`Demo.comp_id'_assoc` is not written in the source. It is generated "
    "from `Demo.comp_id'`, the declaration shown, by the attribute `reassoc`: its "
    "reassociated form.",
    "alias": "`Demo.refl_le` is another name for `Demo.le_refl'`, the declaration "
    "shown.",
}

TEST_GRADING = {
    "first_pass": {
        "provider": "openrouter",
        "model": "test/first-pass",
        "reasoning_effort": "low",
        "temperature": None,
        "max_concurrent": 4,
        "price": "test/first-pass",
        "provider_pin": "test",
        "output_cap": 4096,
    },
    "reviewer": {
        "provider": "openrouter",
        "model": "test/reviewer",
        "reasoning_effort": "medium",
        "temperature": None,
        "max_concurrent": 4,
        "price": "test/reviewer",
        "provider_pin": "test",
        "output_cap": 8192,
    },
    "first_pass_votes": 1,
    "escalation_votes": 3,
    "audit_fraction": 0.3,
    "audit_seed": 7,
    "packet": {},
}

TEST_PRICES = {
    "as_of": "2026-12-06",
    "source": "test prices",
    "status": "unconfirmed",
    "per_million_tokens": {
        "gpt-6.1-terra": {"input": 1.0, "output": 5.0},
        "deepseek/deepseek-v4.1-flash-1017": {"input": 0.14, "output": 0.42},
        "test/first-pass": {"input": 0.1, "output": 0.5},
        "test/reviewer": {"input": 2.0, "output": 10.0},
        "fake": {"input": 0.0, "output": 0.0},
    },
}

TEST_TIERS = {
    "target_wrong_rate": 0.0001,
    "confidence": 0.95,
    "population_declarations": 302000,
    "population_files": 8264,
    "futility_minimum": 5,
    "tiers": {
        "pilot": {"design": "files", "size": 1, "min_declarations": 5, "seed": 1},
        "screening": {
            "design": "declarations",
            "size": 12,
            "seed": 2,
            "supplement_per_class": 2,
        },
        "certification": {
            "design": "declarations",
            "size": 20,
            "seed": 3,
            "looks": [[15, 0], [20, 1]],
        },
        "inputs": {
            "design": "declarations",
            "size": 10,
            "seed": 4,
            "input_allocation": {"wrong": 2, "additions": 1, "exact": 7},
        },
    },
}

PERTURBED = ("Demo.swap_swap", "Demo.Order.lemma3")
"""Declarations whose context differs between routes, labelled wrong."""


def write_database(
    path: Path, route: str | None = None, perturb: tuple[str, ...] = ()
) -> Path:
    """Write an extraction database with statement contexts.

    Args:
        path: Database file to create.
        route: Value of the route column, or None to leave it empty.
        perturb: Names whose context gets an extra line, so routes differ.
    """
    engine = create_engine(f"sqlite:///{path}")
    Base.metadata.create_all(engine)
    engine.dispose()
    connection = sqlite3.connect(path)
    identifier = 0
    for module, declarations in MODULES.items():
        for name, source, origin in declarations:
            identifier += 1
            uses_point = "Point" in source and name != "Demo.Point"
            connection.execute(
                "INSERT INTO declarations (id, name, module, docstring, source_text, "
                "source_link, dependencies) VALUES (?, ?, ?, NULL, ?, ?, ?)",
                (
                    identifier,
                    name,
                    module,
                    source,
                    f"https://example.org/{identifier}",
                    json.dumps(["Demo.Point"]) if uses_point else None,
                ),
            )
            _write_context(connection, name, source, origin, route, name in perturb)
    connection.commit()
    connection.close()
    return path


def _write_context(
    connection: sqlite3.Connection,
    name: str,
    source: str,
    origin: str | None,
    route: str | None,
    perturbed: bool,
) -> None:
    """Insert one statement context, with the route when one is given."""
    context = f"namespace Demo\n{source.split(':=')[0].strip()}"
    if perturbed:
        context += "\nvariable [Fintype α]"
    values: tuple[Any, ...] = (name, context, NOTES.get(origin) if origin else None)
    columns = "name, context, note"
    if route is not None:
        values += (route,)
        columns += ", route"
    marks = ", ".join("?" * len(values))
    connection.execute(
        f"INSERT INTO statement_contexts ({columns}) VALUES ({marks})", values
    )


def _export_line(module: str, name: str, source: str) -> dict:
    """One exporter line for a test declaration."""
    stripped = source.lstrip("@[a-z_]] ")
    kind = "theorem" if stripped.startswith(("theorem", "lemma")) else "def"
    kind = {"Demo.instMulNat": "instance", "Demo.Point": "structure"}.get(name, kind)
    statement = source.split(":", 1)[-1].split(":=")[0].strip()
    record = {
        "name": name,
        "module": module,
        "kind": kind,
        "flags": [],
        "signature": f"{name} : {statement}",
        "type_constants": ["Demo.Point"]
        if "Point" in source and name != "Demo.Point"
        else [],
    }
    if kind == "def":
        record["value"] = source.split(":=")[-1].strip()
    return record


def write_export(path: Path) -> Path:
    """Write a grading reference in the exporter's line format."""
    header = {
        "schema": "lean-explore-statements",
        "version": 1,
        "lean_version": "test",
        "modules": list(MODULES),
    }
    lines = [header]
    for module, declarations in MODULES.items():
        lines += [
            _export_line(module, name, source) for name, source, _ in declarations
        ]
    lines.append(
        {
            "name": "Demo.Point.x",
            "module": "Demo.Algebra",
            "kind": "projection",
            "flags": ["projection"],
            "signature": "Demo.Point.x (self : Demo.Point) : ℕ",
            "type_constants": ["Demo.Point"],
        }
    )
    text = "\n".join(json.dumps(line, ensure_ascii=False) for line in lines) + "\n"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def databases(tmp_path: Path) -> dict[str, Path]:
    """Parser, exact and main databases; two contexts differ between routes."""
    return {
        "parser": write_database(tmp_path / "parser.db", route="source"),
        "exact": write_database(
            tmp_path / "exact.db",
            route="environment",
            perturb=PERTURBED,
        ),
        "main": write_database(tmp_path / "main.db"),
    }


def write_labels(path: Path) -> Path:
    """Write ground-truth findings: the perturbed two wrong, one with additions."""
    wrong = {"module": "Demo", "status": "mismatch", "category": "name-missing"}
    lines = [{"name": name, **wrong} for name in PERTURBED]
    lines.append(
        {
            "name": "Demo.Order.lemma5",
            "module": "Demo.Order",
            "status": "lean-additions",
            "category": "lean-additions",
        }
    )
    text = "".join(json.dumps(line) + "\n" for line in lines)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def labels(tmp_path: Path) -> Path:
    """Input-status findings for the test databases."""
    return write_labels(tmp_path / "input-status.jsonl")


@pytest.fixture
def export(tmp_path: Path) -> Path:
    """A grading reference for the test databases."""
    return write_export(tmp_path / "export.jsonl")


@pytest.fixture
def config_dir(tmp_path: Path) -> Path:
    """The shipped arm matrix and assumptions, with test grading, prices and tiers."""
    directory = tmp_path / "config"
    directory.mkdir()
    for name in ("arms.json", "assumptions.json"):
        shutil.copyfile(CONFIG_DIRECTORY / name, directory / name)
    for name, value in (
        ("grading.json", TEST_GRADING),
        ("prices.json", TEST_PRICES),
        ("tiers.json", TEST_TIERS),
    ):
        (directory / name).write_text(json.dumps(value), encoding="utf-8")
    return directory


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any attempt to open a network connection or start a process.

    A started process, such as the Codex app server, could reach a provider
    without this process opening a socket, so processes are refused too.
    """

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access attempted")

    def no_process(*args: object, **kwargs: object) -> None:
        raise AssertionError("a process was started")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(subprocess, "Popen", no_process)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", no_process)
    monkeypatch.setattr(asyncio, "create_subprocess_shell", no_process)
    monkeypatch.setattr(os, "system", no_process)
    for name in ("execv", "execve", "execvp", "posix_spawn", "posix_spawnp"):
        if hasattr(os, name):
            monkeypatch.setattr(os, name, no_process)
