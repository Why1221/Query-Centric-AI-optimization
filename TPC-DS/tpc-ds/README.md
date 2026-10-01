# Query SQL

Each numbered directory contains one query's SQL. `query_prepare.sql` materializes `pred_table` and its oracle predicate label. `query_org.sql` and `query_pred.sql` retain the original query forms.

Run queries through `../revision/run.py`, which prepares one query at a time and selects the corresponding aggregate and feature columns from `../experiments.py`. Generated result CSVs in these directories are excluded from publication.
