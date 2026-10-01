"""Generate a local TPC-DS DuckDB database without copying benchmark data."""
import argparse
import json
from pathlib import Path
import duckdb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=Path('data/tpcds.duckdb'))
    parser.add_argument('--scale', type=float, default=1)
    args = parser.parse_args()
    if args.scale <= 0:
        parser.error('Scale must be positive')
    path = args.database.resolve()
    if path.exists():
        parser.error('Database already exists; choose a new path')
    path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(path)) as con:
        con.execute('INSTALL tpcds')
        con.execute('LOAD tpcds')
        con.execute(f'CALL dsdgen(sf={args.scale})')
        counts = {name: con.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0]
                  for (name,) in con.execute('SHOW TABLES').fetchall()}
    path.with_suffix('.manifest.json').write_text(json.dumps(dict(
        generator='DuckDB tpcds extension', duckdb=duckdb.__version__, scale=args.scale,
        table_rows=counts), indent=2)+'\n')
    print(f'Created {path}. Keep this database out of Git.')


if __name__ == '__main__':
    main()
