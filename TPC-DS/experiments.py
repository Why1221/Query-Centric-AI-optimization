"""
TPC-DS Strategy 2 experiment helpers.

This module implements Strategy 2 experiment helpers, including:

1. Sample oracle-labeled training rows.
2. Train one DecisionTreeClassifier.
3. Score unsampled rows with predict_proba.
4. For the current baseline, trust only very obvious negatives.
5. For the audit variant, sample the trusted-negative pool to debias the estimate.
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier


DB_PATH = "./db"
DEFAULT_QUERY_NUM = 55
DEFAULT_THRESHOLD = 0.9
DEFAULT_SAMPLE_PCTS = list(range(1, 21))
DEFAULT_N_TRIALS = 20
DEFAULT_MAX_DEPTH = None
DEFAULT_MIN_SAMPLES_LEAF = 5
DEFAULT_AUDIT_SAMPLE_PCT = 5.0
DEFAULT_RANDOM_SEED = 42
FIGURES_DIR = Path("./figures")


def safe_matthews_corrcoef(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return MCC for imbalanced binary labels, falling back to NaN when undefined."""
    if len(y_true) == 0:
        return np.nan
    try:
        return float(matthews_corrcoef(y_true, y_pred))
    except Exception:
        return np.nan


def compute_binary_error_stats(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return confusion-style counts/rates for binary labels."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    actual_neg = y_true == 0
    actual_pos = y_true == 1
    pred_neg = y_pred == 0
    pred_pos = y_pred == 1

    tn = int(np.sum(actual_neg & pred_neg))
    fp = int(np.sum(actual_neg & pred_pos))
    fn = int(np.sum(actual_pos & pred_neg))
    tp = int(np.sum(actual_pos & pred_pos))

    neg_count = int(actual_neg.sum())
    pos_count = int(actual_pos.sum())

    return {
        "tree_true_negative_count": tn,
        "tree_false_positive_count": fp,
        "tree_false_negative_count": fn,
        "tree_true_positive_count": tp,
        "tree_negative_count": neg_count,
        "tree_positive_count": pos_count,
        "tree_false_positive_rate": float(fp / neg_count) if neg_count > 0 else np.nan,
        "tree_false_negative_rate": float(fn / pos_count) if pos_count > 0 else np.nan,
    }


QUERY_CONFIGS = {
    53: {
        "method": "SUM",
        "exclude_cols": [
            "i_category",
            "i_category_id",
            "i_class",
            "i_class_id",
            "i_brand",
            "i_brand_id",
        ],
        "non_feature_cols": [
            "i_item_sk",
            "i_item_id",
            "i_rec_start_date",
            "i_rec_end_date",
            "i_item_desc",
            "i_formulation",
            "i_product_name",
            "ss_sold_date_sk",
            "ss_item_sk",
            "ss_customer_sk",
            "ss_cdemo_sk",
            "ss_hdemo_sk",
            "ss_addr_sk",
            "ss_store_sk",
            "ss_promo_sk",
            "ss_ticket_number",
            "s_store_id",
        ],
        "default_agg_column": "ss_sales_price",
        "allowed_agg_columns": ["ss_sales_price"],
        "agg_result_names": {
            "ss_sales_price": "Total Sales",
        },
    },
    7: {
        "method": "AVG",
        "exclude_cols": [
            "cd_gender",
            "cd_marital_status",
            "cd_education_status",
        ],
        "non_feature_cols": [
            "cd_demo_sk",
            "ss_sold_date_sk",
            "ss_item_sk",
            "ss_customer_sk",
            "ss_cdemo_sk",
            "ss_hdemo_sk",
            "ss_addr_sk",
            "ss_store_sk",
            "ss_promo_sk",
            "ss_ticket_number",
            "i_item_id",
            "i_item_sk",
            "p_promo_sk",
            "p_promo_id",
        ],
        "default_agg_column": "ss_sales_price",
        "allowed_agg_columns": [
            "ss_quantity",
            "ss_list_price",
            "ss_coupon_amt",
            "ss_sales_price",
        ],
        "agg_result_names": {
            "ss_quantity": "Average Quantity",
            "ss_list_price": "Average List Price",
            "ss_coupon_amt": "Average Coupon Amount",
            "ss_sales_price": "Average Sales Price",
        },
    },
    55: {
        "method": "COUNT",
        "exclude_cols": [
            "i_manager_id",
        ],
        "non_feature_cols": [
            "i_item_sk",
            "i_item_id",
            "i_rec_start_date",
            "i_rec_end_date",
            "i_item_desc",
            "i_formulation",
            "i_product_name",
            "ss_sold_date_sk",
            "ss_item_sk",
            "ss_customer_sk",
            "ss_cdemo_sk",
            "ss_hdemo_sk",
            "ss_addr_sk",
            "ss_store_sk",
            "ss_promo_sk",
            "ss_ticket_number",
        ],
        "default_agg_column": None,
        "allowed_agg_columns": [],
        "agg_result_names": {
            None: "Total Count",
        },
    },
    52: {
        "method": "SUM",
        "exclude_cols": [
            "i_manager_id",
        ],
        "non_feature_cols": [
            "i_item_sk",
            "i_item_id",
            "i_rec_start_date",
            "i_rec_end_date",
            "i_item_desc",
            "i_formulation",
            "i_product_name",
            "ss_sold_date_sk",
            "ss_item_sk",
            "ss_customer_sk",
            "ss_cdemo_sk",
            "ss_hdemo_sk",
            "ss_addr_sk",
            "ss_store_sk",
            "ss_promo_sk",
            "ss_ticket_number",
        ],
        "default_agg_column": "ss_ext_sales_price",
        "allowed_agg_columns": ["ss_ext_sales_price"],
        "agg_result_names": {
            "ss_ext_sales_price": "Total Extended Sales",
        },
    },
    56: {
        "method": "SUM",
        "exclude_cols": [
            "i_color",
        ],
        "non_feature_cols": [
            "i_item_sk",
            "i_item_id",
            "i_rec_start_date",
            "i_rec_end_date",
            "i_item_desc",
            "i_formulation",
            "i_product_name",
            "sold_date_sk",
            "customer_sk",
            "addr_sk",
        ],
        "default_agg_column": "ext_sales_price",
        "allowed_agg_columns": ["ext_sales_price"],
        "agg_result_names": {
            "ext_sales_price": "Total Multi-Channel Sales",
        },
    },
    13: {
        "method": "AVG",
        "exclude_cols": [
            "cd_marital_status",
            "cd_education_status",
            "hd_dep_count",
        ],
        "non_feature_cols": [],
        "default_agg_column": "ss_ext_sales_price",
        "allowed_agg_columns": ["ss_ext_sales_price"],
        "agg_result_names": {
            "ss_ext_sales_price": "Average Extended Sales Price",
        },
    },
    50: {
        "method": "COUNT",
        "exclude_cols": [
            "return_delay_days",
            "ss_sold_date_sk",
            "sr_returned_date_sk",
        ],
        "non_feature_cols": [
            "s_store_name",
            "s_street_number",
            "s_street_name",
            "s_street_type",
            "s_suite_number",
            "s_city",
            "s_county",
            "s_state",
            "s_zip",
            "ss_item_sk",
            "ss_customer_sk",
            "ss_ticket_number",
        ],
        "default_agg_column": None,
        "allowed_agg_columns": [],
        "agg_result_names": {
            None: "30-Day Return Count",
        },
    },
    54: {
        "method": "COUNT",
        "exclude_cols": [],
        "non_feature_cols": [
            "c_customer_sk",
            "c_current_addr_sk",
        ],
        "default_agg_column": None,
        "allowed_agg_columns": [],
        "agg_result_names": {
            None: "Sports Fitness Customer Count",
        },
    },
}


def get_connection(db_path: str = DB_PATH) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"IMPORT DATABASE '{db_path}';")
    return con


def read_sql(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def split_sql_statements(sql_text: str) -> list[str]:
    sql_clean = "\n".join(
        line for line in sql_text.splitlines() if not line.strip().startswith("--")
    )
    return [stmt.strip() for stmt in sql_clean.split(";") if stmt.strip()]


def drop_temp_tables(con: duckdb.DuckDBPyConnection) -> None:
    for table_name in ["pred_table", "item_label", "cd_label", "hd_label", "ca_label"]:
        con.execute(f"DROP TABLE IF EXISTS {table_name}")


def resolve_agg_column(query_num: int, agg_column: str | None = None) -> str | None:
    if query_num not in QUERY_CONFIGS:
        raise ValueError(f"Unsupported QUERY_NUM={query_num}. Available: {sorted(QUERY_CONFIGS)}")

    query_config = QUERY_CONFIGS[query_num]
    if query_config["method"] == "COUNT":
        return None

    if agg_column is None:
        return query_config["default_agg_column"]

    if agg_column not in query_config["allowed_agg_columns"]:
        allowed = ", ".join(query_config["allowed_agg_columns"])
        raise ValueError(
            f"Invalid AGG_COLUMN={agg_column!r} for Q{query_num}. Available columns: {allowed}"
        )

    return agg_column


def format_agg_description(agg_column: str | None) -> str:
    return agg_column if agg_column is not None else "COUNT(*)"


def load_pred_table(query_num: int, db_path: str = DB_PATH) -> pd.DataFrame:
    query_dir = Path(f"./tpc-ds/{query_num}")
    query_prepare_path = query_dir / "query_prepare.sql"
    con = get_connection(db_path)
    try:
        drop_temp_tables(con)
        con.execute(read_sql(query_prepare_path))
        pred_table = con.execute("SELECT * FROM pred_table").fetchdf()
    finally:
        con.close()
    return pred_table


def encode_features(df: pd.DataFrame, feature_cols: list[str]) -> tuple[np.ndarray, dict[str, LabelEncoder]]:
    encoded = df[feature_cols].copy()
    encoders: dict[str, LabelEncoder] = {}

    for col in feature_cols:
        series = encoded[col]
        if pd.api.types.is_numeric_dtype(series):
            encoded[col] = series.fillna(0)
            continue

        encoder = LabelEncoder()
        encoded[col] = encoder.fit_transform(series.astype("string").fillna("NA"))
        encoders[col] = encoder

    return encoded.to_numpy(dtype=float), encoders


def get_feature_columns(pred_table: pd.DataFrame, query_num: int) -> list[str]:
    query_config = QUERY_CONFIGS[query_num]
    excluded = set(query_config["exclude_cols"]) | set(query_config["non_feature_cols"]) | {"label"}
    return [col for col in pred_table.columns if col not in excluded]


def compute_aggregate(labels: np.ndarray, method: str, agg_values: np.ndarray | None = None) -> float:
    labels = np.asarray(labels, dtype=int)
    positive_mask = labels == 1

    if method == "SUM":
        if agg_values is None:
            raise ValueError("SUM requires agg_values.")
        return float(np.asarray(agg_values, dtype=float)[positive_mask].sum())

    if method == "COUNT":
        return float(positive_mask.sum())

    if method == "AVG":
        if agg_values is None:
            raise ValueError("AVG requires agg_values.")
        if positive_mask.sum() == 0:
            return 0.0
        return float(np.asarray(agg_values, dtype=float)[positive_mask].mean())

    raise ValueError(f"Unsupported method: {method}")


def estimate_aggregate_with_audit(
    *,
    method: str,
    confirmed_labels: np.ndarray,
    confirmed_values: np.ndarray | None,
    audit_labels: np.ndarray,
    audit_values: np.ndarray | None,
    trusted_negative_pool_size: int,
) -> dict[str, float]:
    confirmed_labels = np.asarray(confirmed_labels, dtype=int)
    audit_labels = np.asarray(audit_labels, dtype=int)

    confirmed_count_component = float(confirmed_labels.sum())
    audit_estimated_count_component = 0.0
    confirmed_sum_component = 0.0
    audit_estimated_sum_component = 0.0

    if method == "COUNT":
        if len(audit_labels) > 0:
            audit_estimated_count_component = trusted_negative_pool_size * float(audit_labels.mean())
        estimated_agg = confirmed_count_component + audit_estimated_count_component
    elif method == "SUM":
        if confirmed_values is None or audit_values is None:
            raise ValueError("SUM audit estimate requires aggregate values.")
        confirmed_values = np.asarray(confirmed_values, dtype=float)
        audit_values = np.asarray(audit_values, dtype=float)
        confirmed_sum_component = float((confirmed_labels * confirmed_values).sum())
        if len(audit_labels) > 0:
            audit_estimated_sum_component = trusted_negative_pool_size * float((audit_labels * audit_values).mean())
        estimated_agg = confirmed_sum_component + audit_estimated_sum_component
    elif method == "AVG":
        if confirmed_values is None or audit_values is None:
            raise ValueError("AVG audit estimate requires aggregate values.")
        confirmed_values = np.asarray(confirmed_values, dtype=float)
        audit_values = np.asarray(audit_values, dtype=float)
        confirmed_sum_component = float((confirmed_labels * confirmed_values).sum())
        if len(audit_labels) > 0:
            audit_estimated_count_component = trusted_negative_pool_size * float(audit_labels.mean())
            audit_estimated_sum_component = trusted_negative_pool_size * float((audit_labels * audit_values).mean())
        total_count = confirmed_count_component + audit_estimated_count_component
        total_sum = confirmed_sum_component + audit_estimated_sum_component
        estimated_agg = total_sum / total_count if total_count > 0 else 0.0
    else:
        raise ValueError(f"Unsupported method: {method}")

    return {
        "estimated_agg": float(estimated_agg),
        "confirmed_count_component": float(confirmed_count_component),
        "audit_estimated_count_component": float(audit_estimated_count_component),
        "confirmed_sum_component": float(confirmed_sum_component),
        "audit_estimated_sum_component": float(audit_estimated_sum_component),
    }


def sample_pct_to_rows(sample_pct: float, total_rows: int) -> int:
    if sample_pct <= 0 or sample_pct > 100:
        raise ValueError("sample_pct must be between 0 and 100.")
    return min(total_rows, max(1, int(round(total_rows * sample_pct / 100))))


def prepare_strategy2_data(
    query_num: int,
    agg_column: str | None = None,
    db_path: str = DB_PATH,
) -> dict[str, object]:
    query_dir = Path(f"./tpc-ds/{query_num}")
    resolved_agg_column = resolve_agg_column(query_num, agg_column)
    query_config = QUERY_CONFIGS[query_num]
    pred_table = load_pred_table(query_num, db_path=db_path)
    feature_cols = get_feature_columns(pred_table, query_num)
    X_all, encoders = encode_features(pred_table, feature_cols)
    y_all = pred_table["label"].fillna(0).astype(int).to_numpy()
    agg_values = None
    if resolved_agg_column is not None:
        agg_values = pred_table[resolved_agg_column].fillna(0).to_numpy(dtype=float)

    true_agg = compute_aggregate(y_all, query_config["method"], agg_values)

    return {
        "query_num": query_num,
        "query_dir": query_dir,
        "pred_table": pred_table,
        "query_config": query_config,
        "method": query_config["method"],
        "agg_column": resolved_agg_column,
        "result_name": query_config["agg_result_names"][resolved_agg_column],
        "feature_cols": feature_cols,
        "X_all": X_all,
        "y_all": y_all,
        "agg_values": agg_values,
        "true_agg": true_agg,
        "total_rows": len(pred_table),
        "encoders": encoders,
    }


def get_binary_probabilities(model: DecisionTreeClassifier, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(X) == 0:
        return np.array([], dtype=float), np.array([], dtype=float)

    probabilities = model.predict_proba(X)
    positive_probs = np.zeros(len(X), dtype=float)
    negative_probs = np.zeros(len(X), dtype=float)

    for class_index, class_label in enumerate(model.classes_):
        if int(class_label) == 1:
            positive_probs = probabilities[:, class_index]
        elif int(class_label) == 0:
            negative_probs = probabilities[:, class_index]

    if len(model.classes_) == 1:
        only_label = int(model.classes_[0])
        if only_label == 1:
            positive_probs = np.ones(len(X), dtype=float)
            negative_probs = np.zeros(len(X), dtype=float)
        else:
            positive_probs = np.zeros(len(X), dtype=float)
            negative_probs = np.ones(len(X), dtype=float)

    if len(model.classes_) == 2 and np.allclose(negative_probs, 0.0):
        negative_probs = 1.0 - positive_probs
    if len(model.classes_) == 2 and np.allclose(positive_probs, 0.0):
        positive_probs = 1.0 - negative_probs

    return positive_probs, negative_probs


def run_hybrid_trial(
    *,
    X_all: np.ndarray,
    y_all: np.ndarray,
    agg_values: np.ndarray | None,
    method: str,
    true_agg: float,
    query_num: int,
    agg_column: str | None,
    result_name: str,
    n_sample: int,
    trial: int,
    threshold: float,
    max_depth: int | None,
    min_samples_leaf: int,
    random_seed: int,
) -> dict[str, object]:
    total_rows = len(y_all)
    rng = np.random.default_rng(random_seed)
    sampled_idx = np.sort(rng.choice(total_rows, size=n_sample, replace=False))
    unsampled_mask = np.ones(total_rows, dtype=bool)
    unsampled_mask[sampled_idx] = False
    unsampled_idx = np.flatnonzero(unsampled_mask)

    X_train = X_all[sampled_idx]
    y_train = y_all[sampled_idx]
    depth_label = max_depth if max_depth is not None else "unlimited"

    model = DecisionTreeClassifier(
        max_depth=max_depth,
        class_weight="balanced",
        min_samples_leaf=min_samples_leaf,
        random_state=random_seed,
    )
    model.fit(X_train, y_train)

    final_labels = y_all.copy()
    positive_probs, negative_probs = get_binary_probabilities(model, X_all[unsampled_idx])
    tree_pred_labels = (positive_probs >= negative_probs).astype(int)
    tree_error_stats = compute_binary_error_stats(y_all[unsampled_idx], tree_pred_labels)
    negative_confidence_mask = negative_probs >= threshold

    trusted_negative_idx = unsampled_idx[negative_confidence_mask]
    oracle_confirm_idx = unsampled_idx[~negative_confidence_mask]
    final_labels[trusted_negative_idx] = 0
    final_labels[oracle_confirm_idx] = y_all[oracle_confirm_idx]

    estimated_agg = compute_aggregate(final_labels, method, agg_values)
    accuracy = float((final_labels == y_all).mean())
    if true_agg == 0:
        error_pct = 0.0
    else:
        error_pct = abs(estimated_agg - true_agg) / abs(true_agg) * 100

    oracle_train_count = int(n_sample)
    oracle_fallback_count = int(len(oracle_confirm_idx))
    total_oracle_calls = oracle_train_count + oracle_fallback_count
    oracle_call_pct = total_oracle_calls / total_rows * 100
    high_confidence_count = int(len(trusted_negative_idx))
    low_confidence_count = int(len(oracle_confirm_idx))
    unsampled_count = int(len(unsampled_idx))
    tree_mcc = safe_matthews_corrcoef(y_all[unsampled_idx], tree_pred_labels)

    return {
        "query_num": query_num,
        "method": method,
        "agg_column": agg_column,
        "result_name": result_name,
        "max_depth": depth_label,
        "threshold": threshold,
        "min_samples_leaf": int(min_samples_leaf),
        "n_sample": int(n_sample),
        "trial": int(trial),
        "oracle_train_count": oracle_train_count,
        "oracle_fallback_count": oracle_fallback_count,
        "total_oracle_calls": total_oracle_calls,
        "oracle_call_pct": oracle_call_pct,
        "unsampled_count": unsampled_count,
        "high_confidence_count": high_confidence_count,
        "low_confidence_count": low_confidence_count,
        "auto_pred_count": 0,
        "trusted_negative_count": high_confidence_count,
        "oracle_confirm_count": low_confidence_count,
        "tree_mcc": tree_mcc,
        **tree_error_stats,
        "accuracy": accuracy,
        "estimated_agg": float(estimated_agg),
        "true_agg": float(true_agg),
        "error_pct": float(error_pct),
    }


def run_hybrid_audit_trial(
    *,
    X_all: np.ndarray,
    y_all: np.ndarray,
    agg_values: np.ndarray | None,
    method: str,
    true_agg: float,
    query_num: int,
    agg_column: str | None,
    result_name: str,
    n_sample: int,
    trial: int,
    threshold: float,
    audit_sample_pct: float,
    max_depth: int | None,
    min_samples_leaf: int,
    random_seed: int,
) -> dict[str, object]:
    total_rows = len(y_all)
    rng = np.random.default_rng(random_seed)
    sampled_idx = np.sort(rng.choice(total_rows, size=n_sample, replace=False))
    unsampled_mask = np.ones(total_rows, dtype=bool)
    unsampled_mask[sampled_idx] = False
    unsampled_idx = np.flatnonzero(unsampled_mask)

    X_train = X_all[sampled_idx]
    y_train = y_all[sampled_idx]
    depth_label = max_depth if max_depth is not None else "unlimited"

    model = DecisionTreeClassifier(
        max_depth=max_depth,
        class_weight="balanced",
        min_samples_leaf=min_samples_leaf,
        random_state=random_seed,
    )
    model.fit(X_train, y_train)

    positive_probs, negative_probs = get_binary_probabilities(model, X_all[unsampled_idx])
    tree_pred_labels = (positive_probs >= negative_probs).astype(int)
    tree_error_stats = compute_binary_error_stats(y_all[unsampled_idx], tree_pred_labels)
    negative_confidence_mask = negative_probs >= threshold

    trusted_negative_idx = unsampled_idx[negative_confidence_mask]
    oracle_confirm_idx = unsampled_idx[~negative_confidence_mask]

    trusted_negative_pool_size = int(len(trusted_negative_idx))
    if trusted_negative_pool_size > 0:
        audit_sample_count = sample_pct_to_rows(audit_sample_pct, trusted_negative_pool_size)
        audit_idx = np.sort(rng.choice(trusted_negative_idx, size=audit_sample_count, replace=False))
    else:
        audit_sample_count = 0
        audit_idx = np.array([], dtype=int)

    confirmed_idx = np.sort(np.concatenate([sampled_idx, oracle_confirm_idx]))
    confirmed_labels = y_all[confirmed_idx]
    confirmed_values = agg_values[confirmed_idx] if agg_values is not None else None
    audit_labels = y_all[audit_idx]
    audit_values = agg_values[audit_idx] if agg_values is not None else None

    estimate_parts = estimate_aggregate_with_audit(
        method=method,
        confirmed_labels=confirmed_labels,
        confirmed_values=confirmed_values,
        audit_labels=audit_labels,
        audit_values=audit_values,
        trusted_negative_pool_size=trusted_negative_pool_size,
    )
    estimated_agg = float(estimate_parts["estimated_agg"])

    pseudo_final_labels = y_all.copy()
    pseudo_final_labels[trusted_negative_idx] = 0
    pseudo_final_labels[oracle_confirm_idx] = y_all[oracle_confirm_idx]
    accuracy = float((pseudo_final_labels == y_all).mean())

    if true_agg == 0:
        error_pct = 0.0
    else:
        error_pct = abs(estimated_agg - true_agg) / abs(true_agg) * 100

    oracle_train_count = int(n_sample)
    oracle_fallback_count = int(len(oracle_confirm_idx))
    total_oracle_calls = oracle_train_count + oracle_fallback_count + audit_sample_count
    oracle_call_pct = total_oracle_calls / total_rows * 100
    high_confidence_count = int(len(trusted_negative_idx))
    low_confidence_count = int(len(oracle_confirm_idx))
    unsampled_count = int(len(unsampled_idx))
    audit_positive_rate = float(audit_labels.mean()) if audit_sample_count > 0 else np.nan
    tree_mcc = safe_matthews_corrcoef(y_all[unsampled_idx], tree_pred_labels)

    return {
        "query_num": query_num,
        "method": method,
        "agg_column": agg_column,
        "result_name": result_name,
        "max_depth": depth_label,
        "threshold": threshold,
        "audit_sample_pct": float(audit_sample_pct),
        "min_samples_leaf": int(min_samples_leaf),
        "n_sample": int(n_sample),
        "trial": int(trial),
        "oracle_train_count": oracle_train_count,
        "oracle_fallback_count": oracle_fallback_count,
        "audit_sample_count": int(audit_sample_count),
        "total_oracle_calls": int(total_oracle_calls),
        "oracle_call_pct": float(oracle_call_pct),
        "unsampled_count": unsampled_count,
        "high_confidence_count": high_confidence_count,
        "low_confidence_count": low_confidence_count,
        "auto_pred_count": 0,
        "trusted_negative_count": high_confidence_count,
        "trusted_negative_pool_size": trusted_negative_pool_size,
        "oracle_confirm_count": low_confidence_count,
        "tree_mcc": tree_mcc,
        **tree_error_stats,
        "audit_positive_rate": audit_positive_rate,
        "confirmed_count_component": float(estimate_parts["confirmed_count_component"]),
        "audit_estimated_count_component": float(estimate_parts["audit_estimated_count_component"]),
        "confirmed_sum_component": float(estimate_parts["confirmed_sum_component"]),
        "audit_estimated_sum_component": float(estimate_parts["audit_estimated_sum_component"]),
        "accuracy": accuracy,
        "estimated_agg": float(estimated_agg),
        "true_agg": float(true_agg),
        "error_pct": float(error_pct),
    }


def run_strategy2_experiment(
    prepared: dict[str, object],
    *,
    sample_sizes: list[int] | None = None,
    sample_pcts: list[float] | None = None,
    n_trials: int = DEFAULT_N_TRIALS,
    threshold: float = DEFAULT_THRESHOLD,
    max_depth: int | None = DEFAULT_MAX_DEPTH,
    min_samples_leaf: int = DEFAULT_MIN_SAMPLES_LEAF,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    query_num = int(prepared["query_num"])
    method = str(prepared["method"])
    agg_column = prepared["agg_column"]
    result_name = str(prepared["result_name"])
    X_all = np.asarray(prepared["X_all"], dtype=float)
    y_all = np.asarray(prepared["y_all"], dtype=int)
    agg_values = prepared["agg_values"]
    true_agg = float(prepared["true_agg"])
    total_rows = int(prepared["total_rows"])

    if sample_pcts is not None:
        sample_plan = [(float(sample_pct), sample_pct_to_rows(float(sample_pct), total_rows)) for sample_pct in sample_pcts]
    else:
        if sample_sizes is None:
            sample_sizes = [sample_pct_to_rows(sample_pct, total_rows) for sample_pct in DEFAULT_SAMPLE_PCTS]
        sample_plan = [(n_sample / total_rows * 100, int(n_sample)) for n_sample in sample_sizes]

    results: list[dict[str, object]] = []
    for sample_pct, n_sample in sample_plan:
        if n_sample > total_rows:
            continue

        trial_errors = []
        trial_oracle_pcts = []
        for trial in range(n_trials):
            trial_seed = random_seed + query_num * 100000 + n_sample * 100 + trial
            trial_result = run_hybrid_trial(
                X_all=X_all,
                y_all=y_all,
                agg_values=agg_values,
                method=method,
                true_agg=true_agg,
                query_num=query_num,
                agg_column=agg_column,
                result_name=result_name,
                n_sample=n_sample,
                trial=trial,
                threshold=threshold,
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                random_seed=trial_seed,
            )
            results.append(trial_result)
            trial_result["train_sample_pct"] = float(sample_pct)
            trial_errors.append(float(trial_result["error_pct"]))
            trial_oracle_pcts.append(float(trial_result["oracle_call_pct"]))

        print(
            f"pct={sample_pct:>5.2f}% ({n_sample:>6d} rows) | "
            f"mean_oracle={np.mean(trial_oracle_pcts):>6.2f}% | "
            f"mean_error={np.mean(trial_errors):>6.2f}%"
        )

    results_df = pd.DataFrame(results)
    summary_df = build_result_summary(results_df)
    return results_df, summary_df


def run_strategy2_s1_audit_experiment(
    prepared: dict[str, object],
    *,
    sample_sizes: list[int] | None = None,
    sample_pcts: list[float] | None = None,
    n_trials: int = DEFAULT_N_TRIALS,
    threshold: float = DEFAULT_THRESHOLD,
    audit_sample_pct: float = DEFAULT_AUDIT_SAMPLE_PCT,
    max_depth: int | None = DEFAULT_MAX_DEPTH,
    min_samples_leaf: int = DEFAULT_MIN_SAMPLES_LEAF,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    query_num = int(prepared["query_num"])
    method = str(prepared["method"])
    agg_column = prepared["agg_column"]
    result_name = str(prepared["result_name"])
    X_all = np.asarray(prepared["X_all"], dtype=float)
    y_all = np.asarray(prepared["y_all"], dtype=int)
    agg_values = prepared["agg_values"]
    true_agg = float(prepared["true_agg"])
    total_rows = int(prepared["total_rows"])

    if sample_pcts is not None:
        sample_plan = [
            (float(sample_pct), sample_pct_to_rows(float(sample_pct), total_rows))
            for sample_pct in sample_pcts
        ]
    else:
        if sample_sizes is None:
            sample_sizes = [sample_pct_to_rows(sample_pct, total_rows) for sample_pct in DEFAULT_SAMPLE_PCTS]
        sample_plan = [(n_sample / total_rows * 100, int(n_sample)) for n_sample in sample_sizes]

    results: list[dict[str, object]] = []
    for sample_pct, n_sample in sample_plan:
        if n_sample > total_rows:
            continue

        trial_errors = []
        trial_oracle_pcts = []
        for trial in range(n_trials):
            trial_seed = random_seed + query_num * 100000 + n_sample * 100 + trial
            trial_result = run_hybrid_audit_trial(
                X_all=X_all,
                y_all=y_all,
                agg_values=agg_values,
                method=method,
                true_agg=true_agg,
                query_num=query_num,
                agg_column=agg_column,
                result_name=result_name,
                n_sample=n_sample,
                trial=trial,
                threshold=threshold,
                audit_sample_pct=audit_sample_pct,
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                random_seed=trial_seed,
            )
            trial_result["train_sample_pct"] = float(sample_pct)
            results.append(trial_result)
            trial_errors.append(float(trial_result["error_pct"]))
            trial_oracle_pcts.append(float(trial_result["oracle_call_pct"]))

        print(
            f"pct={sample_pct:>5.2f}% ({n_sample:>6d} rows) | "
            f"audit={audit_sample_pct:>4.1f}% | "
            f"mean_oracle={np.mean(trial_oracle_pcts):>6.2f}% | "
            f"mean_error={np.mean(trial_errors):>6.2f}%"
        )

    results_df = pd.DataFrame(results)
    summary_df = build_audit_result_summary(results_df)
    return results_df, summary_df


def build_result_summary(results_df: pd.DataFrame) -> pd.DataFrame:
    if results_df.empty:
        return pd.DataFrame()

    summary_df = (
        results_df.groupby(
            [
                "query_num",
                "method",
                "agg_column",
                "result_name",
                "max_depth",
                "threshold",
                "min_samples_leaf",
                "train_sample_pct",
                "n_sample",
            ],
            dropna=False,
        )
        .agg(
            mean_oracle_train_count=("oracle_train_count", "mean"),
            mean_oracle_fallback_count=("oracle_fallback_count", "mean"),
            mean_total_oracle_calls=("total_oracle_calls", "mean"),
            mean_oracle_call_pct=("oracle_call_pct", "mean"),
            mean_high_confidence_count=("high_confidence_count", "mean"),
            mean_low_confidence_count=("low_confidence_count", "mean"),
            mean_tree_false_positive_count=("tree_false_positive_count", "mean"),
            mean_tree_false_negative_count=("tree_false_negative_count", "mean"),
            mean_tree_false_positive_rate=("tree_false_positive_rate", "mean"),
            mean_tree_false_negative_rate=("tree_false_negative_rate", "mean"),
            mean_tree_mcc=("tree_mcc", "mean"),
            mean_accuracy=("accuracy", "mean"),
            mean_error_pct=("error_pct", "mean"),
            median_oracle_call_pct=("oracle_call_pct", "median"),
            error_median=("error_pct", "median"),
            error_25=("error_pct", lambda series: series.quantile(0.25)),
            error_75=("error_pct", lambda series: series.quantile(0.75)),
        )
        .reset_index()
        .sort_values("n_sample")
    )
    return summary_df


def build_audit_result_summary(results_df: pd.DataFrame) -> pd.DataFrame:
    if results_df.empty:
        return pd.DataFrame()

    summary_df = (
        results_df.groupby(
            [
                "query_num",
                "method",
                "agg_column",
                "result_name",
                "max_depth",
                "threshold",
                "audit_sample_pct",
                "min_samples_leaf",
                "train_sample_pct",
                "n_sample",
            ],
            dropna=False,
        )
        .agg(
            mean_oracle_train_count=("oracle_train_count", "mean"),
            mean_oracle_fallback_count=("oracle_fallback_count", "mean"),
            mean_audit_sample_count=("audit_sample_count", "mean"),
            mean_total_oracle_calls=("total_oracle_calls", "mean"),
            mean_oracle_call_pct=("oracle_call_pct", "mean"),
            mean_high_confidence_count=("high_confidence_count", "mean"),
            mean_low_confidence_count=("low_confidence_count", "mean"),
            mean_trusted_negative_pool_size=("trusted_negative_pool_size", "mean"),
            mean_tree_false_positive_count=("tree_false_positive_count", "mean"),
            mean_tree_false_negative_count=("tree_false_negative_count", "mean"),
            mean_tree_false_positive_rate=("tree_false_positive_rate", "mean"),
            mean_tree_false_negative_rate=("tree_false_negative_rate", "mean"),
            mean_tree_mcc=("tree_mcc", "mean"),
            mean_audit_positive_rate=("audit_positive_rate", "mean"),
            mean_confirmed_count_component=("confirmed_count_component", "mean"),
            mean_audit_estimated_count_component=("audit_estimated_count_component", "mean"),
            mean_confirmed_sum_component=("confirmed_sum_component", "mean"),
            mean_audit_estimated_sum_component=("audit_estimated_sum_component", "mean"),
            mean_accuracy=("accuracy", "mean"),
            mean_error_pct=("error_pct", "mean"),
            median_oracle_call_pct=("oracle_call_pct", "median"),
            error_median=("error_pct", "median"),
            error_25=("error_pct", lambda series: series.quantile(0.25)),
            error_75=("error_pct", lambda series: series.quantile(0.75)),
        )
        .reset_index()
        .sort_values("n_sample")
    )
    return summary_df


def build_s2_distribution_summary(results_df: pd.DataFrame) -> pd.DataFrame:
    if results_df.empty:
        return pd.DataFrame()

    group_cols = [
        "query_num",
        "method",
        "agg_column",
        "result_name",
        "max_depth",
        "threshold",
        "min_samples_leaf",
        "train_sample_pct",
        "n_sample",
    ]
    if "audit_sample_pct" in results_df.columns:
        group_cols.insert(6, "audit_sample_pct")

    summary_df = (
        results_df.groupby(group_cols, dropna=False)
        .agg(
            oracle_call_pct_mean=("oracle_call_pct", "mean"),
            error_mean=("error_pct", "mean"),
            error_25=("error_pct", lambda series: series.quantile(0.25)),
            error_75=("error_pct", lambda series: series.quantile(0.75)),
        )
        .reset_index()
        .sort_values("oracle_call_pct_mean")
    )
    return summary_df


def plot_strategy2_sweep(
    results_df: pd.DataFrame,
    *,
    query_num: int,
    method: str,
    agg_column: str | None,
    threshold: float,
    min_samples_leaf: int,
    query_dir: str | Path | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    summary_df = build_result_summary(results_df)
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        summary_df["median_oracle_call_pct"],
        summary_df["error_median"],
        "-o",
        linewidth=2,
        markersize=5,
        color="#1f77b4",
    )
    ax.fill_between(
        summary_df["median_oracle_call_pct"],
        summary_df["error_25"],
        summary_df["error_75"],
        alpha=0.18,
        color="#1f77b4",
    )

    ax.set_xlabel("Oracle Call Percentage (%)")
    ax.set_ylabel("Aggregate Error (%)")
    ax.set_title(
        f"Q{query_num}: Oracle Calls vs Aggregate Error "
        f"({format_agg_description(agg_column)}, {method}, "
        f"threshold={threshold:.1f}, min_leaf={min_samples_leaf})"
    )
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if query_dir is not None:
        query_dir = Path(query_dir)
        fig.savefig(query_dir / "sweep_plot.pdf", dpi=150, bbox_inches="tight")
        fig.savefig(query_dir / "sweep_plot.png", dpi=150, bbox_inches="tight")

    return fig, ax


def plot_s2_distribution(
    results_df: pd.DataFrame,
    *,
    query_num: int,
    filename_prefix: str = "s2_distribution_plot",
    color: str = "#1f77b4",
    figures_dir: str | Path = FIGURES_DIR,
) -> tuple[plt.Figure, plt.Axes, Path]:
    summary_df = build_s2_distribution_summary(results_df)
    fig, ax = plt.subplots(figsize=(8.8, 5.4))

    ax.plot(
        summary_df["oracle_call_pct_mean"],
        summary_df["error_mean"],
        "-o",
        linewidth=2,
        markersize=5,
        color=color,
    )
    ax.fill_between(
        summary_df["oracle_call_pct_mean"],
        summary_df["error_25"],
        summary_df["error_75"],
        alpha=0.18,
        color=color,
    )

    ax.set_xlabel("Oracle Call Percentage (%)")
    ax.set_ylabel("Aggregate Error (%)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    output_path = figures_dir / f"{filename_prefix}_{query_num}.pdf"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    return fig, ax, output_path


def plot_oracle_usage(
    summary_df: pd.DataFrame,
    *,
    query_num: int,
    threshold: float,
    min_samples_leaf: int,
    query_dir: str | Path | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        summary_df["n_sample"],
        summary_df["mean_total_oracle_calls"],
        "-o",
        linewidth=2,
        markersize=5,
        color="#ff7f0e",
    )

    ax.set_xlabel("Training Sample Size")
    ax.set_ylabel("Mean Total Oracle Calls")
    ax.set_title(
        f"Q{query_num}: Oracle Usage (threshold={threshold:.1f}, min_leaf={min_samples_leaf})"
    )
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if query_dir is not None:
        query_dir = Path(query_dir)
        fig.savefig(query_dir / "oracle_usage_plot.pdf", dpi=150, bbox_inches="tight")
        fig.savefig(query_dir / "oracle_usage_plot.png", dpi=150, bbox_inches="tight")

    return fig, ax


def save_strategy2_outputs(
    results_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    query_dir: str | Path,
    result_filename: str = "result.csv",
    summary_filename: str = "result_summary.csv",
) -> tuple[Path, Path]:
    query_dir = Path(query_dir)
    query_dir.mkdir(parents=True, exist_ok=True)
    result_path = query_dir / result_filename
    summary_path = query_dir / summary_filename
    results_df.to_csv(result_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    return result_path, summary_path


def run_and_save_default_experiment() -> tuple[pd.DataFrame, pd.DataFrame]:
    prepared = prepare_strategy2_data(DEFAULT_QUERY_NUM)
    results_df, summary_df = run_strategy2_experiment(
        prepared,
        sample_pcts=DEFAULT_SAMPLE_PCTS,
        n_trials=DEFAULT_N_TRIALS,
        threshold=DEFAULT_THRESHOLD,
        max_depth=DEFAULT_MAX_DEPTH,
        min_samples_leaf=DEFAULT_MIN_SAMPLES_LEAF,
        random_seed=DEFAULT_RANDOM_SEED,
    )
    save_strategy2_outputs(results_df, summary_df, prepared["query_dir"])
    plot_strategy2_sweep(
        results_df,
        query_num=int(prepared["query_num"]),
        method=str(prepared["method"]),
        agg_column=prepared["agg_column"],
        threshold=DEFAULT_THRESHOLD,
        min_samples_leaf=DEFAULT_MIN_SAMPLES_LEAF,
        query_dir=prepared["query_dir"],
    )
    plot_oracle_usage(
        summary_df,
        query_num=int(prepared["query_num"]),
        threshold=DEFAULT_THRESHOLD,
        min_samples_leaf=DEFAULT_MIN_SAMPLES_LEAF,
        query_dir=prepared["query_dir"],
    )
    return results_df, summary_df


if __name__ == "__main__":
    print(f"Running Q{DEFAULT_QUERY_NUM} with threshold={DEFAULT_THRESHOLD:.1f}")
    run_and_save_default_experiment()
