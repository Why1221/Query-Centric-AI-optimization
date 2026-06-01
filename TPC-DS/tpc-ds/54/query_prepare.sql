CREATE TEMP TABLE pred_table AS (
    WITH cs_or_ws_sales AS (
        SELECT
            cs_sold_date_sk AS sold_date_sk,
            cs_bill_customer_sk AS customer_sk,
            cs_item_sk AS item_sk
        FROM catalog_sales

        UNION ALL

        SELECT
            ws_sold_date_sk AS sold_date_sk,
            ws_bill_customer_sk AS customer_sk,
            ws_item_sk AS item_sk
        FROM web_sales
    )
    SELECT
        c.c_customer_sk,
        c.c_current_addr_sk,
        COUNT(*) AS may_purchase_events,
        MAX(CASE WHEN i.i_category = 'Sports' AND i.i_class = 'fitness' THEN 1 ELSE 0 END) AS label
    FROM cs_or_ws_sales sales
    JOIN item i ON i.i_item_sk = sales.item_sk
    JOIN date_dim d ON d.d_date_sk = sales.sold_date_sk
    JOIN customer c ON c.c_customer_sk = sales.customer_sk
    WHERE d.d_moy = 5
      AND d.d_year = 2000
    GROUP BY
        c.c_customer_sk,
        c.c_current_addr_sk
);
