-- Q53: Aggregate using predicted labels
SELECT SUM(ss_sales_price) as total_sales
FROM pred_table
WHERE label = 1;
