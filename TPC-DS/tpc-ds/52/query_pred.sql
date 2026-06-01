SELECT SUM(ss_ext_sales_price) AS total_ext_sales
FROM pred_table
WHERE label = 1;
