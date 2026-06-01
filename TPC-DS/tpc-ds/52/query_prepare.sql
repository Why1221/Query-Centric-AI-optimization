CREATE TEMP TABLE item_label AS (
    SELECT
        *,
        CASE
            WHEN i_manager_id = 1 THEN 1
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
        dt.d_year,
        dt.d_moy,
        dt.d_dom,
        dt.d_qoy
    FROM item_label i
    JOIN store_sales ss ON ss.ss_item_sk = i.i_item_sk
    JOIN date_dim dt ON dt.d_date_sk = ss.ss_sold_date_sk
    WHERE dt.d_moy = 11
      AND dt.d_year = 1999
);
