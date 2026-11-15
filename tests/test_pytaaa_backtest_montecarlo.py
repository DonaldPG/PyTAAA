"""Tests for pytaaa_backtest_montecarlo CLI entry point."""

import os
import pytest
from click.testing import CliRunner

from pytaaa_backtest_montecarlo import main
from functions.backtesting.config_helpers import extract_model_identifier


class TestCliHelpText:
    """Tests for CLI help output."""

    def test_cli_help_text(self):
        """Test that --help exits cleanly and shows expected text."""
        runner = CliRunner()
        result = runner.invoke(main, ["--help"])
        assert result.exit_code == 0
        assert "--json" in result.output


class TestCliMissingArgs:
    """Tests for CLI missing argument handling."""

    def test_cli_missing_json_exits(self):
        """Test that running without --json raises a usage error."""
        runner = CliRunner()
        result = runner.invoke(main, [])
        assert result.exit_code != 0

    def test_cli_json_must_exist(self):
        """Test that a nonexistent JSON file causes an error."""
        runner = CliRunner()
        result = runner.invoke(main, ["--json", "/nonexistent/path.json"])
        assert result.exit_code != 0


class TestExtractModelIdentifierFromCliModule:
    """Integration test: import and test helper used by CLI."""

    def test_extract_model_identifier_from_cli_module(self):
        """Verify the config helper imported by the CLI module works."""
        result = extract_model_identifier(
            "/Users/user/pyTAAA_data/sp500_pine/webpage"
        )
        assert result == "sp500_pine"


class TestCliExtrapOptions:
    """--fixed-weight-method and --seed reach the Monte Carlo runner."""

    @pytest.mark.parametrize(
        "args, expected_fixed",
        [([], False),
         (["--fixed-weight-method", "--seed", "7"], True),
         (["--random-weight-method"], False)],
    )
    def test_options_passed_to_runner(
        self, tmp_path, monkeypatch, args, expected_fixed
    ):
        """Options parse and are forwarded via output_paths."""
        import numpy as np

        import pytaaa_backtest_montecarlo as cli

        json_fn = tmp_path / "cfg.json"
        json_fn.write_text("{}")
        monkeypatch.setattr(
            cli, "get_json_params",
            lambda *a, **k: {"symbols_file": "Naz100_symbols.txt"},
        )
        monkeypatch.setattr(
            cli, "setup_output_paths",
            lambda fn: ("naz100_extrap", str(tmp_path), str(tmp_path)),
        )
        captured = {}

        def fake_run(json_path, n_trials, output_paths):
            captured.update(output_paths)
            captured["draw"] = np.random.random()
            return {"best_sharpe": 1.0, "best_trial": 0}

        monkeypatch.setattr(cli, "run_monte_carlo_backtest", fake_run)
        result = CliRunner().invoke(
            main, ["--json", str(json_fn), "--trials", "2", *args]
        )
        assert result.exit_code == 0, result.output
        assert captured["fixed_weight_method"] is expected_fixed
        if "--seed" in args:
            np.random.seed(7)
            assert captured["draw"] == np.random.random()
