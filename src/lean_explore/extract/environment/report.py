"""The counts that reconciling a package records, and the lines it logs."""

import logging
from collections import Counter
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class Reconciliation:
    """What reconciling a package's parser output with its export did."""

    covered_files: int = 0
    uncovered_modules: list[str] = field(default_factory=list)
    """Modules with a source file that the export does not cover."""

    inconsistent_modules: dict[str, str] = field(default_factory=dict)
    """Covered modules read by the parser alone, with the first mismatch."""

    matched_by_name: int = 0
    matched_by_range: int = 0
    export_only: Counter[str] = field(default_factory=Counter)
    """Rows the parser has no declaration for, by kind."""

    dropped: Counter[str] = field(default_factory=Counter)
    """Parser declarations without an indexed constant, by reason."""

    with_parent: Counter[str] = field(default_factory=Counter)
    """Rows from the export alone shown as generated from a declaration of
    the file, by how that declaration was found."""

    missing_files: int = 0
    """Indexed constants of covered modules without a source file."""

    fallback_rows: int = 0
    """Rows of uncovered and inconsistent modules, built by the parser."""

    repeated_names: int = 0
    """Rows left out because an earlier row has the same name."""

    exporter_repeated_names: int = 0
    """Lines the exporter left out for the same reason."""

    disambiguated: Counter[str] = field(default_factory=Counter)
    """Rows whose signature Lean printed again with more detail, by the
    detail added."""

    def log(self) -> None:
        """Log what was combined."""
        self._log_rows()
        self._log_fallback()

    def _log_rows(self) -> None:
        """Log how the rows were built."""
        logger.info(
            "Exact statements for %d files: %d rows matched by name, %d by "
            "range, %d from the export alone (%s)",
            self.covered_files,
            self.matched_by_name,
            self.matched_by_range,
            sum(self.export_only.values()),
            ", ".join(f"{k} {v}" for k, v in self.export_only.most_common()),
        )
        if self.with_parent:
            logger.info(
                "Rows from the export alone shown with the declaration that "
                "generates them: %d (%s)",
                sum(self.with_parent.values()),
                ", ".join(f"{k} {v}" for k, v in self.with_parent.most_common()),
            )
        if self.disambiguated:
            logger.info(
                "Signatures printed again to tell apart parts that print the "
                "same: %d (%s)",
                sum(self.disambiguated.values()),
                ", ".join(f"{k} {v}" for k, v in self.disambiguated.most_common()),
            )
        if self.repeated_names or self.exporter_repeated_names:
            logger.info(
                "One row per name, from the module Lean assigns it to: %d "
                "repeated rows left out here, %d by the exporter",
                self.repeated_names,
                self.exporter_repeated_names,
            )
        if self.dropped:
            logger.info(
                "Dropped parser declarations: %s",
                ", ".join(f"{k} {v}" for k, v in self.dropped.most_common()),
            )

    def _log_fallback(self) -> None:
        """Log the modules read by the parser alone."""
        logger.log(
            logging.WARNING if self.fallback_rows else logging.INFO,
            "Fallback to reconstructed statements: %d rows from %d modules "
            "(%d not in the export, %d not matching it)",
            self.fallback_rows,
            len(self.uncovered_modules) + len(self.inconsistent_modules),
            len(self.uncovered_modules),
            len(self.inconsistent_modules),
        )
        if self.uncovered_modules:
            logger.warning(
                "Modules not in the export include %s",
                ", ".join(self.uncovered_modules[:5]),
            )
        for module, reason in self.inconsistent_modules.items():
            logger.warning(
                "STALE BUILD: %s was not built from its source (%s), so its "
                "statements are reconstructed from the source. Rebuild it with "
                "`lake build %s`, export the package again and rerun the parse.",
                module,
                reason,
                module,
            )
        if self.missing_files:
            logger.warning(
                "%d exported constants are in modules without a source file",
                self.missing_files,
            )
