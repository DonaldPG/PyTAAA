import os
import sys
import click

from functions.GetParams import get_symbols_file, get_json_params
from functions.UpdateSymbols_inHDF5 import UpdateHDF_yf
from functions.clean_quote_data import fix_quotes
from functions.hdf_quote_repair import repair_hdf_quotes, resolve_hdf_target
from functions.readSymbols import get_symbols_changes


def start_quote_update(json_fn, mode="incremental"):
    # get data file path
    _data_store = get_symbols_file(json_fn)
    _data_path = os.path.abspath(os.path.join(_data_store, "..", ".."))
    symbols_dir, symbols_fn = os.path.split(_data_store)
    params = get_json_params(json_fn)
    stock_list = params["stockList"]

    print(
        f"Running quote_update ({mode}) with {_data_path}\n"
        f"Stock list: {stock_list}"
    )

    # Refresh only the universe explicitly referenced by this JSON.
    symbols_file_lower = _data_store.lower()
    expected_token = {
        "Naz100": "naz100",
        "SP500": "sp500",
    }.get(stock_list)
    removed_tickers = []
    added_tickers = []
    if expected_token and expected_token in symbols_file_lower:
        _, removed_tickers, added_tickers = get_symbols_changes(json_fn)
        print(
            "Updated symbols list before quote refresh: "
            f"stock_list={stock_list}, "
            f"added={len(added_tickers)}, removed={len(removed_tickers)}"
        )
    else:
        print(
            "Skipped symbols list refresh: "
            f"stock_list={stock_list}, symbols_file={_data_store}"
        )

    if str(mode).lower() == "full":
        fix_quotes(
            json_fn,
            _data_path,
            stockList=stock_list,
            removed_tickers=removed_tickers,
            added_tickers=added_tickers,
        )
    else:
        UpdateHDF_yf(
            symbols_dir,
            symbols_fn,
            json_fn,
            commit=True,
            removed_tickers=removed_tickers,
            added_tickers=added_tickers,
        )

    return


@click.command()
@click.option(
    "--json",
    "json_fn",
    type=click.Path(exists=True),
    help="Path to the JSON file with PyTAAA parameters",
)
@click.option(
    "--repair-hdf",
    is_flag=True,
    default=False,
    help="Run standalone fail-closed HDF5 quote repair (no pre-repair update).",
)
@click.option(
    "--scan-csv",
    type=click.Path(exists=True),
    default=None,
    help="Mode A holdings-scan CSV; omitted triggers Mode B general HDF5 scan.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Strictly read-only dry run; writes only audit reports to --audit-dir.",
)
@click.option(
    "--override-csv",
    type=click.Path(exists=True),
    default=None,
    help="Optional Tier 2 override CSV (symbol,date,adj_close,source_citation).",
)
@click.option(
    "--symbols",
    type=str,
    default=None,
    help="Optional comma-separated subset of symbols to repair.",
)
@click.option(
    "--audit-dir",
    type=click.Path(),
    default="./repair_audit",
    show_default=True,
    help="Directory for repair audit CSV/JSON artifacts.",
)
@click.option(
    "--mode",
    type=click.Choice(["incremental", "full"], case_sensitive=False),
    default="incremental",
    show_default=True,
    help="Quote update mode: fast incremental daily update or full reconciliation.",
)
@click.option(
    "--force-overwrite",
    is_flag=True,
    default=False,
    help="Allow overwriting windows already in /_pytaaa_repaired_windows.",
)
def main(
    json_fn,
    repair_hdf,
    scan_csv,
    dry_run,
    override_csv,
    symbols,
    audit_dir,
    mode,
    force_overwrite,
):
    if not json_fn:
        click.echo(
            "Please specify a JSON file with PyTAAA parameters using the "
            "--json tag."
        )
        return

    if repair_hdf:
        symbols_filter = (
            {s.strip() for s in symbols.split(",") if s.strip()}
            if symbols
            else None
        )
        try:
            hdf5_path, target_key, symbols_file = resolve_hdf_target(json_fn)
            result = repair_hdf_quotes(
                hdf5_path=hdf5_path,
                target_key=target_key,
                symbols_file=symbols_file,
                scan_csv_path=scan_csv,
                override_csv_path=override_csv,
                symbols_filter=symbols_filter,
                dry_run=dry_run,
                audit_dir=audit_dir,
                force_overwrite=force_overwrite,
            )
        except Exception as exc:  # noqa: BLE001
            click.echo(f"HDF5 quote repair failed: {exc}", err=True)
            sys.exit(1)

        click.echo(
            f"HDF5 repair {'(dry-run) ' if dry_run else ''}complete: "
            f"total={result.total_incidents}, "
            f"repaired={result.repaired_count}, "
            f"verified_halts={result.verified_halt_count}, "
            f"unresolved={result.unresolved_count}"
        )
        click.echo(f"Audit CSV: {result.audit_csv_path}")
        click.echo(f"Unresolved CSV: {result.unresolved_csv_path}")
        if result.exit_code != 0:
            sys.exit(result.exit_code)
        return

    start_quote_update(json_fn, mode=mode)


if __name__ == '__main__':
    main()