CREATE TEMP TABLE pred_table AS (
    SELECT
        s.s_store_name,
        s.s_company_id,
        s.s_street_number,
        s.s_street_name,
        s.s_street_type,
        s.s_suite_number,
        s.s_city,
        s.s_county,
        s.s_state,
        s.s_zip,
        ss.ss_sold_date_sk,
        sr.sr_returned_date_sk,
        ss.ss_item_sk,
        ss.ss_customer_sk,
        ss.ss_ticket_number,
        sr.sr_return_quantity,
        sr.sr_return_amt,
        sr.sr_return_tax,
        (sr.sr_returned_date_sk - ss.ss_sold_date_sk) AS return_delay_days,
        CASE
            WHEN (sr.sr_returned_date_sk - ss.ss_sold_date_sk) <= 30 THEN 1
            ELSE 0
        END AS label
    FROM store_sales ss
    JOIN store_returns sr
        ON ss.ss_ticket_number = sr.sr_ticket_number
       AND ss.ss_item_sk = sr.sr_item_sk
       AND ss.ss_customer_sk = sr.sr_customer_sk
    JOIN store s ON ss.ss_store_sk = s.s_store_sk
    JOIN date_dim d1 ON ss.ss_sold_date_sk = d1.d_date_sk
    JOIN date_dim d2 ON sr.sr_returned_date_sk = d2.d_date_sk
    WHERE d2.d_year = 2002
      AND d2.d_moy = 9
);
