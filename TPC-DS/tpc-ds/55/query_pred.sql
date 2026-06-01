-- Q55: COUNT aggregate using predicted labels
SELECT COUNT(*) as total_count
FROM pred_table
WHERE label = 1;
