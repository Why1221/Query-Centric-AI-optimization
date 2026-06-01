# TPC-DS Data

The generated table data is intentionally not committed to GitHub because it is large.

Keep these files in this directory:

- `schema.sql`: DuckDB table definitions.
- `load.sql`: DuckDB load script for local CSV files.

## Regenerate The Data

Use the official TPC-DS tools, or a compatible `tpcds-kit` build, to generate the table data locally.

Example using `dsdgen` at scale factor 1:

```bash
dsdgen -scale 1 -dir ./db -force
```

This project expects one no-header file per table in `db/`, with names matching `load.sql`, for example:

```text
db/store_sales.csv
db/catalog_sales.csv
db/web_sales.csv
```

If your generator writes TPC-DS `.dat` files with `|` delimiters, either convert them to the `.csv` files expected by `load.sql`, or update `load.sql` to use the generated delimiter and filenames.

## Load Into DuckDB

From the repository root, run the schema and load scripts in DuckDB:

```sql
.read db/schema.sql
.read db/load.sql
```

After that, the experiment scripts and notebooks can read the local `db/` directory.

