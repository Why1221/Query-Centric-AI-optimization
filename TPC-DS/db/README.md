# Local TPC-DS tables

Do not upload the table CSV files. They can exceed a gigabyte even at a modest scale factor.

The preferred path is `python prepare.py --database data/tpcds.duckdb` from the parent directory. See [the TPC-DS guide](../README.md).

For existing DuckDB CSV exports, keep these files together:

```text
my_export/
  schema.sql
  load.sql
  store_sales.csv
  ... other tables referenced by load.sql
```

Run `python revision/run.py --csv-dir my_export --output results/from_csv` from `TPC-DS/`. The runner resolves the CSV paths against the supplied export directory, so the export need not be at its original workstation path.

To create a CSV export from a generated database for the legacy notebooks:

```bash
python - <<'PY'
import duckdb
with duckdb.connect('data/tpcds.duckdb', read_only=True) as con:
    con.execute("EXPORT DATABASE 'data/tpcds_export' (FORMAT CSV)")
PY
```

Run the command from `TPC-DS/` and use a new export directory. DuckDB writes its own matching schema and load scripts. To use the legacy notebooks, set their database import directory to this export, or place the export in an empty local `db/` folder. Never overwrite an existing dataset just to run a notebook. [DuckDB export documentation](https://duckdb.org/docs/lts/sql/statements/export) describes the generated format.
