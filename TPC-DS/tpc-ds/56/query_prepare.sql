CREATE TEMP TABLE item_label AS (
    SELECT
        *,
        CASE
            WHEN i_color IN ('firebrick', 'rosy', 'white') THEN 1
            ELSE 0
        END AS label
    FROM item
);

CREATE TEMP TABLE pred_table AS (
    SELECT
        'store' AS sales_channel,
        i.*,
        ss.ss_sold_date_sk AS sold_date_sk,
        ss.ss_customer_sk AS customer_sk,
        ss.ss_addr_sk AS addr_sk,
        ss.ss_ext_sales_price AS ext_sales_price,
        d.d_year,
        d.d_moy,
        ca.ca_gmt_offset
    FROM item_label i
    JOIN store_sales ss ON ss.ss_item_sk = i.i_item_sk
    JOIN date_dim d ON d.d_date_sk = ss.ss_sold_date_sk
    JOIN customer_address ca ON ca.ca_address_sk = ss.ss_addr_sk
    WHERE d.d_year = 1998
      AND d.d_moy = 3
      AND ca.ca_gmt_offset = -6

    UNION ALL

    SELECT
        'catalog' AS sales_channel,
        i.*,
        cs.cs_sold_date_sk AS sold_date_sk,
        cs.cs_bill_customer_sk AS customer_sk,
        cs.cs_bill_addr_sk AS addr_sk,
        cs.cs_ext_sales_price AS ext_sales_price,
        d.d_year,
        d.d_moy,
        ca.ca_gmt_offset
    FROM item_label i
    JOIN catalog_sales cs ON cs.cs_item_sk = i.i_item_sk
    JOIN date_dim d ON d.d_date_sk = cs.cs_sold_date_sk
    JOIN customer_address ca ON ca.ca_address_sk = cs.cs_bill_addr_sk
    WHERE d.d_year = 1998
      AND d.d_moy = 3
      AND ca.ca_gmt_offset = -6

    UNION ALL

    SELECT
        'web' AS sales_channel,
        i.*,
        ws.ws_sold_date_sk AS sold_date_sk,
        ws.ws_bill_customer_sk AS customer_sk,
        ws.ws_bill_addr_sk AS addr_sk,
        ws.ws_ext_sales_price AS ext_sales_price,
        d.d_year,
        d.d_moy,
        ca.ca_gmt_offset
    FROM item_label i
    JOIN web_sales ws ON ws.ws_item_sk = i.i_item_sk
    JOIN date_dim d ON d.d_date_sk = ws.ws_sold_date_sk
    JOIN customer_address ca ON ca.ca_address_sk = ws.ws_bill_addr_sk
    WHERE d.d_year = 1998
      AND d.d_moy = 3
      AND ca.ca_gmt_offset = -6
);
