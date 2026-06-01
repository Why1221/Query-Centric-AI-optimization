CREATE TEMP TABLE pred_table AS (
    SELECT
        ss.ss_quantity,
        ss.ss_ext_sales_price,
        ss.ss_ext_wholesale_cost,
        ss.ss_sales_price,
        ss.ss_net_profit,
        cd.cd_marital_status,
        cd.cd_education_status,
        hd.hd_dep_count,
        ca.ca_country,
        ca.ca_state,
        CASE
            WHEN (
                cd.cd_marital_status = 'U'
                AND cd.cd_education_status = 'Advanced Degree'
                AND hd.hd_dep_count = 3
            )
            OR (
                cd.cd_marital_status = 'M'
                AND cd.cd_education_status = 'Primary'
                AND hd.hd_dep_count = 1
            )
            OR (
                cd.cd_marital_status = 'D'
                AND cd.cd_education_status = 'Secondary'
                AND hd.hd_dep_count = 1
            ) THEN 1
            ELSE 0
        END AS label
    FROM store_sales ss
    JOIN store s ON s.s_store_sk = ss.ss_store_sk
    JOIN customer_demographics cd ON cd.cd_demo_sk = ss.ss_cdemo_sk
    JOIN household_demographics hd ON hd.hd_demo_sk = ss.ss_hdemo_sk
    JOIN customer_address ca ON ca.ca_address_sk = ss.ss_addr_sk
    JOIN date_dim d ON d.d_date_sk = ss.ss_sold_date_sk
    WHERE d.d_year = 2001
      AND (
          (
              ca.ca_country = 'United States'
              AND ca.ca_state IN ('AZ', 'NE', 'IA')
              AND ss.ss_net_profit BETWEEN 100 AND 200
          )
          OR (
              ca.ca_country = 'United States'
              AND ca.ca_state IN ('MS', 'CA', 'NV')
              AND ss.ss_net_profit BETWEEN 150 AND 300
          )
          OR (
              ca.ca_country = 'United States'
              AND ca.ca_state IN ('GA', 'TX', 'NJ')
              AND ss.ss_net_profit BETWEEN 50 AND 250
          )
      )
);
