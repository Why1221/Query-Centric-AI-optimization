-- TPC-DS Q55: Label from item manager predicate
-- Oracle part: i_manager_id (excluded from tree features)
-- Tree can learn from: ss_ext_sales_price, i_current_price, i_brand, i_category, etc.
-- Aggregate: COUNT (how many sales match the predicate)

CREATE TEMP TABLE item_label AS (
    SELECT *,
        CASE
            WHEN i_manager_id = 33
            THEN 1
            ELSE 0
        END AS label
    FROM item
);

CREATE TEMP TABLE pred_table AS (
    SELECT
        i.*,
        ss.ss_sold_date_sk,
        ss.ss_item_sk,
        ss.ss_customer_sk,
        ss.ss_cdemo_sk,
        ss.ss_hdemo_sk,
        ss.ss_addr_sk,
        ss.ss_store_sk,
        ss.ss_promo_sk,
        ss.ss_ticket_number,
        ss.ss_quantity,
        ss.ss_wholesale_cost,
        ss.ss_list_price,
        ss.ss_sales_price,
        ss.ss_ext_discount_amt,
        ss.ss_ext_sales_price,
        ss.ss_ext_wholesale_cost,
        ss.ss_ext_list_price,
        ss.ss_ext_tax,
        ss.ss_coupon_amt,
        ss.ss_net_paid,
        ss.ss_net_paid_inc_tax,
        ss.ss_net_profit,
        d.d_year,
        d.d_moy,
        d.d_dom,
        d.d_qoy
    FROM item_label i
    JOIN store_sales ss ON ss.ss_item_sk = i.i_item_sk
    JOIN date_dim d ON ss.ss_sold_date_sk = d.d_date_sk
    WHERE d.d_moy = 12
      AND d.d_year = 1998
);
