-- TPC-DS Q7: Label from customer demographics predicate
-- Oracle part: cd_gender, cd_marital_status, cd_education_status
-- These are excluded from tree features
-- Tree can learn from: ss_quantity, ss_sales_price, ss_list_price, ss_coupon_amt, etc.

CREATE TEMP TABLE cd_label AS (
    SELECT *,
        CASE
            WHEN cd_gender = 'F'
                 AND cd_marital_status = 'W'
                 AND cd_education_status = '2 yr Degree'
            THEN 1
            ELSE 0
        END AS label
    FROM customer_demographics
);

CREATE TEMP TABLE pred_table AS (
    SELECT
        cd.cd_demo_sk,
        cd.cd_gender,
        cd.cd_marital_status,
        cd.cd_education_status,
        cd.cd_purchase_estimate,
        cd.cd_credit_rating,
        cd.cd_dep_count,
        cd.cd_dep_employed_count,
        cd.cd_dep_college_count,
        cd.label,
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
        i.i_item_id,
        i.i_item_sk,
        i.i_brand_id,
        i.i_brand,
        i.i_manufact_id,
        i.i_manufact,
        i.i_size,
        i.i_color,
        i.i_units,
        i.i_container,
        i.i_manager_id,
        i.i_current_price,
        i.i_wholesale_cost AS i_wholesale_cost,
        i.i_category,
        i.i_category_id,
        i.i_class,
        i.i_class_id,
        p.p_promo_sk,
        p.p_promo_id,
        p.p_channel_email,
        p.p_channel_event,
        p.p_channel_dmail,
        p.p_channel_tv,
        p.p_channel_radio,
        p.p_channel_press,
        p.p_channel_catalog,
        p.p_discount_active,
        d.d_year,
        d.d_moy,
        d.d_dom,
        d.d_qoy
    FROM cd_label cd
    JOIN store_sales ss ON ss.ss_cdemo_sk = cd.cd_demo_sk
    JOIN date_dim d ON ss.ss_sold_date_sk = d.d_date_sk
    JOIN item i ON ss.ss_item_sk = i.i_item_sk
    JOIN promotion p ON ss.ss_promo_sk = p.p_promo_sk
    WHERE d.d_year = 1998
      AND (p.p_channel_email = 'N' OR p.p_channel_event = 'N')
);
