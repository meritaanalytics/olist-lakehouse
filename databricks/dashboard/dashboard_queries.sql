-- Olist dashboard datasets. In the AI/BI dashboard: Data tab > Create from SQL, one dataset per block.
-- Catalog and schema: workspace.olist

-- DS1: headline numbers (counter tiles)
SELECT
  (SELECT ROUND(SUM(revenue),0) FROM workspace.olist.gold_agg_monthly_revenue)        AS total_revenue,
  (SELECT SUM(orders)           FROM workspace.olist.gold_agg_monthly_revenue)        AS total_orders,
  (SELECT ROUND(100*SUM(late_orders)/SUM(delivered_orders),1)
     FROM workspace.olist.gold_agg_delivery_by_state)                                 AS late_pct,
  (SELECT repeat_rate_pct FROM workspace.olist.gold_agg_repeat_customers)             AS repeat_rate_pct;

-- DS2: monthly revenue (line chart; x = year_month, y = revenue)
SELECT year_month, revenue, orders, revenue_growth_pct
FROM workspace.olist.gold_agg_monthly_revenue
WHERE year_month BETWEEN '2017-01' AND '2018-08'   -- the months with full data
ORDER BY year_month;

-- DS3: top 10 categories (horizontal bar)
SELECT category, revenue
FROM workspace.olist.gold_agg_category_revenue
ORDER BY revenue DESC LIMIT 10;

-- DS4: on-time delivery by state (bar; sort ascending to show the worst states)
SELECT state, delivered_orders, on_time_pct, avg_delivery_days
FROM workspace.olist.gold_agg_delivery_by_state
ORDER BY on_time_pct;

-- DS5: review score by delivery bucket (bar)
SELECT delivery_bucket, avg_review_score, pct_low_scores_1_2, orders
FROM workspace.olist.gold_agg_review_by_delivery
ORDER BY delivery_bucket;

-- DS6: payment mix (pie or bar)
SELECT payment_type, value_share_pct, value
FROM workspace.olist.gold_agg_payment_mix
ORDER BY value DESC;

-- DS7: seller concentration (line: x = seller_pct_rank, y = cum_share_pct)
SELECT seller_pct_rank, cum_share_pct
FROM workspace.olist.gold_agg_seller_concentration
ORDER BY rank;

-- DS8: revenue and freight burden by state (bar for revenue, second chart or table for freight_pct_of_price)
SELECT state, revenue, freight_pct_of_price, orders
FROM workspace.olist.gold_agg_state_revenue
ORDER BY revenue DESC;
