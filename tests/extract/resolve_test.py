"""Tests for resolving the command-line step flags."""

from lean_explore.extract.resolve import resolve_steps
from lean_explore.extract.settings import PipelineSteps


class TestResolveSteps:
    """Tests for resolving tri-state step flags."""

    def test_no_flags_runs_every_step(self):
        """Without flags every step is enabled."""
        assert resolve_steps(False, None, None, None, None) == PipelineSteps(
            True, True, True, True
        )

    def test_explicit_flag_disables_unmentioned_steps(self):
        """Once any step flag is given, only explicitly enabled steps run."""
        assert resolve_steps(False, None, True, None, True) == PipelineSteps(
            False, True, False, True
        )

    def test_run_doc_gen4_alone_disables_all_steps(self):
        """--run-doc-gen4 counts as an explicit selection."""
        assert resolve_steps(True, None, None, None, None) == PipelineSteps(
            False, False, False, False
        )

    def test_lone_negative_flag_disables_all_steps(self):
        """A lone --no-<step> leaves nothing enabled (current behavior)."""
        assert resolve_steps(False, None, None, None, False) == PipelineSteps(
            False, False, False, False
        )

    def test_enabled_names_in_pipeline_order(self):
        """Enabled step names are reported in execution order."""
        steps = PipelineSteps(True, False, True, True)
        assert steps.enabled_names() == ["parse-docs", "embeddings", "index"]
