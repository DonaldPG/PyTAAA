"""Tests for scripts/apply_montecarlo_trial.py."""

import json

import pytest
from click.testing import CliRunner

from scripts.apply_montecarlo_trial import main


@pytest.fixture
def configs(tmp_path):
    """Main config and a trial JSON that differ in tunable and secret keys."""
    main_cfg = {
        "Email": {"PW": "main-secret"},
        "Valuation": {
            "numdaysinfit": 50, "offset": 7,
            "linearFitTarget": "channel_mid", "MA1": 200,
            "performance_store": "/main/store",
        },
    }
    trial_cfg = {
        "Email": {"PW": "trial-secret"},
        "Valuation": {
            "numdaysinfit": 35, "offset": 3,
            "linearFitTarget": "prices", "MA1": 200,
            "performance_store": "/trial/store",
            "trial": "t_004",
        },
    }
    main_path = tmp_path / "main.json"
    trial_path = tmp_path / "trial_004.json"
    main_path.write_text(json.dumps(main_cfg))
    trial_path.write_text(json.dumps(trial_cfg))
    return main_path, trial_path


def test_applies_only_tunable_keys(configs):
    """Tunable keys are copied; paths, secrets and trial are not."""
    main_path, trial_path = configs
    result = CliRunner().invoke(
        main, ["--trial-json", str(trial_path), "--json", str(main_path)]
    )
    assert result.exit_code == 0, result.output
    updated = json.loads(main_path.read_text())
    val = updated["Valuation"]
    assert (val["numdaysinfit"], val["offset"]) == (35, 3)
    assert val["linearFitTarget"] == "prices"
    assert val["performance_store"] == "/main/store"
    assert "trial" not in val
    assert updated["Email"]["PW"] == "main-secret"
    assert "secret" not in result.output
    backups = list(main_path.parent.glob("main.json.bak_*"))
    assert len(backups) == 1
    assert json.loads(backups[0].read_text())["Valuation"]["offset"] == 7


def test_dry_run_writes_nothing(configs):
    """--dry-run reports the diff but leaves files untouched."""
    main_path, trial_path = configs
    before = main_path.read_text()
    result = CliRunner().invoke(
        main, ["--trial-json", str(trial_path), "--json", str(main_path),
               "--dry-run"]
    )
    assert result.exit_code == 0, result.output
    assert "numdaysinfit" in result.output
    assert main_path.read_text() == before
    assert not list(main_path.parent.glob("main.json.bak_*"))
