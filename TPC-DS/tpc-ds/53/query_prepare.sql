-- TPC-DS Q53: Label generation using EXACT original predicate
-- No modifications to predicate values
 
CREATE TEMP TABLE item_label AS (
    SELECT *,
        CASE
            WHEN (i_category IN ('Books', 'Children', 'Electronics')
                  AND i_class IN ('personal', 'portable', 'reference', 'self-help')
                  AND i_brand IN ('scholaramalgamalg #14', 'scholaramalgamalg #7',
                                  'exportiunivamalg #9', 'scholaramalgamalg #9'))
              OR (i_category IN ('Women', 'Music', 'Men')
                  AND i_class IN ('accessories', 'classical', 'fragrances', 'pants')
                  AND i_brand IN ('amalgimporto #1', 'edu packscholar #1',
                                  'exportiimporto #1', 'importoamalg #1'))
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
        d.d_qoy,
        d.d_year,
        d.d_moy,
        d.d_dom,
        s.s_store_name,
        s.s_store_id,
        s.s_number_employees,
        s.s_floor_space,
        s.s_city,
        s.s_state,
        s.s_zip
    FROM item_label i
    JOIN store_sales ss ON ss.ss_item_sk = i.i_item_sk
    JOIN date_dim d ON ss.ss_sold_date_sk = d.d_date_sk
    JOIN store s ON ss.ss_store_sk = s.s_store_sk
    WHERE d.d_month_seq BETWEEN 1199 AND 1210
);