---
name: search-lean
description: Find and read Lean 4 declarations (theorems, lemmas, definitions, instances) in Mathlib, Lean core, and other indexed Lean packages with LeanExplore. Use when writing, repairing, or explaining Lean 4 code or proofs, when a lemma name or import is unknown or failing, when formalizing a mathematical statement, or when asked what a Lean library contains.
---

# Search Lean with LeanExplore

Look declarations up instead of recalling their names: libraries such as
Mathlib rename and move them often.

## Find a declaration

1. Call `search` with what the declaration says in plain English ("a continuous
   function on a compact set attains its maximum") or with all or part of its
   name (`IsCompact.exists_isMaxOn`). Each result has an `id`, its `name`, the
   `module` to import, and usually a one-line description.
2. Pass the ids of the few promising results, together, to `get_source_code`.
   Check the hypotheses, type classes, and argument order against the goal.
3. Import the `module` of the result, and use its full `name` or open its
   namespace.

If nothing fits, search again for the same fact in other words, for a more
general statement, or for a likely name. Mathlib names describe the
conclusion, as in `add_comm` and `continuous_of_discreteTopology`. A `note`
in the answer says when no result is a confident match. Do not present such a
result as the lemma asked for.

## Explore a package

- `search_packages` finds packages by name or topic, or lists them without a
  query. When `total` is more than it returned, raise `limit`.
- `list_files` shows the folders and files directly in a package or folder.
- `get_file_contents` lists the declarations of one file, in order. Give it the
  `module` of a search result to see the lemmas around that result.

To search only some packages, pass their names as `packages`, as in
`["Mathlib"]`.

## Before relying on a result

- The index follows recent versions of each package. A project pinned to an
  older version may lack a declaration or have it under another name, so
  compile the code, or check with `#check`, when a Lean toolchain is available.
- Descriptions from `search` and `get_description` are written by AI. The Lean
  source is what counts.
- `get_source_link` gives a link to cite.
