# Data model and metric definitions

## Layers

| Layer | Tables | Purpose |
|---|---|---|
| Bronze | `bronze_*` (9) | Raw CSVs loaded as text, plus `_source_file` and `_ingested_at`. Nothing is changed. |
| Silver | `silver_*` (9) and `silver_dq_results` | Typed, de-duplicated and validated data. 16 quality checks. |
| Gold | 4 dimensions, 2 facts, 8 aggregates | Star schema and one table per business question. |
| ML | `gold_ml_late_risk`, `gold_customer_segments`, `gold_customer_segment_profile` | Model outputs. |

## Star schema

```
                    gold_dim_date
                         |
gold_dim_customer --- gold_fact_orders      (one row per order)
                         |
gold_dim_customer --- gold_fact_order_items --- gold_dim_product   (one row per order item)
                         |
                    gold_dim_seller
```

Row counts: dim_customer 99,441; dim_seller 3,095; dim_product 32,951; dim_date 800; fact_orders 99,441; fact_order_items 112,650.

### Dimensions
- `gold_dim_customer`: customer_id, customer_unique_id, city, state, zip_prefix, lat, lng. `customer_id` changes with every order, so repeat behaviour uses `customer_unique_id`.
- `gold_dim_seller`: seller_id, city, state, zip_prefix, lat, lng.
- `gold_dim_product`: product_id, category (English), category_pt, photos_qty, weight_g, length_cm, height_cm, width_cm.
- `gold_dim_date`: date_key, date, year, quarter, month, year_month, month_name, day, day_name, is_weekend.

### Facts
- `gold_fact_orders`: order_id, customer_id, purchase_date_key, order_status, items_count, items_value, freight_value, payment_value, main_payment_type, max_installments, delivery_days, delay_days, is_late, review_score.
- `gold_fact_order_items`: order_id, order_item_id, product_id, seller_id, customer_id, purchase_date_key, order_status, price, freight_value, item_total, delivery_days, delay_days, is_late, review_score.

### Aggregates (one per business question)
| Table | Question |
|---|---|
| `gold_agg_monthly_revenue` | Q1 revenue and month-on-month growth |
| `gold_agg_category_revenue` | Q2 top categories |
| `gold_agg_delivery_by_state` | Q3 on-time delivery by state |
| `gold_agg_review_by_delivery` | Q4 late delivery vs review score |
| `gold_agg_payment_mix` | Q5 payment mix |
| `gold_agg_repeat_customers` | Q6 repeat customers |
| `gold_agg_seller_concentration` | Q7 seller concentration |
| `gold_agg_state_revenue` | Q8 revenue and freight burden by state |

## Metric definitions

| Metric | Definition |
|---|---|
| Revenue | Sum of item `price` for orders whose status is not `canceled` or `unavailable`. Freight is excluded. |
| Freight burden | Freight value divided by item price, by state. |
| Late order | `delay_days > 0`, where delay is the delivered date minus the estimated date, both taken as calendar dates (not timestamps). |
| On-time rate | Delivered orders that are not late, divided by delivered orders with a delivery date. |
| Repeat customer | A `customer_unique_id` with more than one order. |
| Delivery bucket | On time or early; late 1 to 3 days; late 4 to 7 days; late more than 7 days. |

## Known small differences
- Customer counts differ slightly between tables: 94,990 in `agg_repeat_customers`, 94,983 in the segmentation (customers without any priced item are excluded there).
- Delivered-order counts differ by a few orders between the delivery tables and the model (96,470 vs 96,476) because of missing state or product details.
