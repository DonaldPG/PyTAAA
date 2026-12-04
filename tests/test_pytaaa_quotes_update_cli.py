"""Offline CLI & daily-script tests for Increment 3 (pytaaa_quotes_update)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from click.testing import CliRunner

import pytaaa_quotes_update


def _make_cfg(tmp_path: Path) -> tuple[Path, Path, Path]:
    sym_dir = tmp_path / "SP500" / "symbols"
    sym_dir.mkdir(parents=True)
    syms_file = sym_dir / "SP500_Symbols.txt"
    syms_file.write_text("AAPL\n", encoding="utf-8")
    hdf_path = sym_dir / "SP500_Symbols_.hdf5"
    with pd.HDFStore(str(hdf_path), mode="w") as st:
        st.put(
            "SP500_Symbols",
            pd.DataFrame(
                {"AAPL": [180.0, 181.0], "CASH": [1.0, 1.0]},
                index=["2026-11-28", "2026-11-30"],
            ),
            format="fixed",
        )
    cfg = tmp_path / "sp500.json"
    cfg.write_text(
        json.dumps(
            {
                "Valuation": {
                    "stockList": "SP500",
                    "symbols_file": str(syms_file),
                    "hdf_store": str(hdf_path),
                }
            }
        ),
        encoding="utf-8",
    )
    return cfg, syms_file, hdf_path


def test_cli_default_incremental_calls_update_hdf_with_changes(
    tmp_path: Path,
) -> None:
    """Default invocation runs get_symbols_changes -> UpdateHDF_yf, not fix_quotes."""
    cfg, syms_file, _ = _make_cfg(tmp_path)
    runner = CliRunner()
    with (
        mock.patch.object(
            pytaaa_quotes_update, "get_symbols_file", return_value=str(syms_file)
        ),
        mock.patch.object(
            pytaaa_quotes_update,
            "get_json_params",
            return_value={"stockList": "SP500"},
        ),
        mock.patch.object(
            pytaaa_quotes_update,
            "get_symbols_changes",
            return_value=([], ["OLD1"], ["NEW1"]),
        ) as m_chg,
        mock.patch.object(pytaaa_quotes_update, "UpdateHDF_yf") as m_upd,
        mock.patch.object(pytaaa_quotes_update, "fix_quotes") as m_fix,
    ):
        res = runner.invoke(pytaaa_quotes_update.main, ["--json", str(cfg)])
        assert res.exit_code == 0, res.output
        m_chg.assert_called_once_with(str(cfg))
        m_upd.assert_called_once()
        assert m_upd.call_args.kwargs["commit"] is True
        assert m_upd.call_args.kwargs["removed_tickers"] == ["OLD1"]
        assert m_upd.call_args.kwargs["added_tickers"] == ["NEW1"]
        m_fix.assert_not_called()


def test_cli_mode_full_calls_fix_quotes(tmp_path: Path) -> None:
    """--mode full runs get_symbols_changes -> fix_quotes, not UpdateHDF_yf."""
    cfg, syms_file, _ = _make_cfg(tmp_path)
    runner = CliRunner()
    with (
        mock.patch.object(
            pytaaa_quotes_update, "get_symbols_file", return_value=str(syms_file)
        ),
        mock.patch.object(
            pytaaa_quotes_update,
            "get_json_params",
            return_value={"stockList": "SP500"},
        ),
        mock.patch.object(
            pytaaa_quotes_update,
            "get_symbols_changes",
            return_value=([], ["OLD1"], ["NEW1"]),
        ) as m_chg,
        mock.patch.object(pytaaa_quotes_update, "UpdateHDF_yf") as m_upd,
        mock.patch.object(pytaaa_quotes_update, "fix_quotes") as m_fix,
    ):
        res = runner.invoke(
            pytaaa_quotes_update.main, ["--json", str(cfg), "--mode", "full"]
        )
        assert res.exit_code == 0, res.output
        m_chg.assert_called_once_with(str(cfg))
        m_fix.assert_called_once()
        assert m_fix.call_args.kwargs["stockList"] == "SP500"
        assert m_fix.call_args.kwargs["removed_tickers"] == ["OLD1"]
        assert m_fix.call_args.kwargs["added_tickers"] == ["NEW1"]
        m_upd.assert_not_called()


def test_cli_repair_hdf_zero_pre_repair_mutation(tmp_path: Path) -> None:
    """--repair-hdf never invokes get_symbols_changes, UpdateHDF_yf, or fix_quotes."""
    cfg, _, _ = _make_cfg(tmp_path)
    runner = CliRunner()
    with (
        mock.patch.object(pytaaa_quotes_update, "get_symbols_changes") as m_chg,
        mock.patch.object(pytaaa_quotes_update, "UpdateHDF_yf") as m_upd,
        mock.patch.object(pytaaa_quotes_update, "fix_quotes") as m_fix,
    ):
        res = runner.invoke(
            pytaaa_quotes_update.main,
            [
                "--json",
                str(cfg),
                "--repair-hdf",
                "--dry-run",
                "--audit-dir",
                str(tmp_path / "audit"),
            ],
        )
        assert res.exit_code == 0, res.output
        m_chg.assert_not_called()
        m_upd.assert_not_called()
        m_fix.assert_not_called()


def test_daily_script_propagates_quote_update_failure(tmp_path: Path) -> None:
    """run_pytaaa_daily.sh enables pipefail and halts downstream jobs on error."""
    repo_root = Path(__file__).resolve().parents[1]
    script_text = (repo_root / "run_pytaaa_daily.sh").read_text(encoding="utf-8")
    assert "set -euo pipefail" in script_text

    # Verify bash pipefail behavior with tee stops downstream execution.
    marker = tmp_path / "downstream_ran"
    log_file = tmp_path / "update.log"
    proc = subprocess.run(
        [
            "bash",
            "-c",
            f"set -euo pipefail\n"
            f"(echo 'quote failed' >&2; exit 1) 2>&1 | tee '{log_file}'\n"
            f"touch '{marker}'\n",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert not marker.exists()
