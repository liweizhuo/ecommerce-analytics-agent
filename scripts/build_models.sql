-- Grain: exactly one row per source order. Never join unaggregated payments to items.
CREATE OR REPLACE TABLE dim_product AS
SELECT p.*, coalesce(t.product_category_name_english,p.product_category_name,'unknown') AS category
FROM raw_products p LEFT JOIN raw_category_translation t USING(product_category_name);

-- Keep full history in raw_reviews. Select latest answer, then creation date; stable ties.
CREATE OR REPLACE TABLE review_canonical AS
SELECT * EXCLUDE(rn) FROM (
 SELECT *, row_number() OVER(PARTITION BY order_id ORDER BY
 try_cast(review_answer_timestamp AS TIMESTAMP) DESC NULLS LAST,
 try_cast(review_creation_date AS TIMESTAMP) DESC NULLS LAST,
 review_id DESC, review_score DESC, coalesce(review_comment_message,'') DESC,
 coalesce(review_comment_title,'') DESC) rn
 FROM raw_reviews
) WHERE rn=1;

CREATE OR REPLACE TABLE fact_order AS
WITH items AS (
 SELECT i.order_id,count(*) AS item_count,count(DISTINCT i.seller_id) AS seller_count,
 count(DISTINCT p.category) AS category_count,
 CASE WHEN count(DISTINCT p.category)=1 THEN min(p.category) END AS single_category,
 CASE WHEN count(DISTINCT i.seller_id)=1 THEN min(i.seller_id) END AS single_seller_id,
 sum(cast(price AS DECIMAL(18,2))) AS item_value,
 sum(cast(freight_value AS DECIMAL(18,2))) AS freight_value
 FROM raw_items i LEFT JOIN dim_product p USING(product_id) GROUP BY i.order_id
), payments AS (
 SELECT order_id,sum(cast(payment_value AS DECIMAL(18,2))) AS payment_value,
 count(*) AS payment_record_count FROM raw_payments GROUP BY order_id
), typed AS (
 SELECT o.order_id,o.customer_id,c.customer_unique_id,c.customer_state,
 o.order_status,try_cast(o.order_purchase_timestamp AS TIMESTAMP) AS purchased_at,
 try_cast(o.order_approved_at AS TIMESTAMP) AS approved_at,
 try_cast(o.order_delivered_carrier_date AS TIMESTAMP) AS carrier_at,
 try_cast(o.order_delivered_customer_date AS TIMESTAMP) AS delivered_at,
 try_cast(o.order_estimated_delivery_date AS TIMESTAMP) AS estimated_at,
 i.* EXCLUDE(order_id),p.* EXCLUDE(order_id),
 r.review_id,try_cast(r.review_score AS INTEGER) AS review_score,
 r.review_comment_title,r.review_comment_message,
 try_cast(r.review_creation_date AS TIMESTAMP) AS review_created_at,
 try_cast(r.review_answer_timestamp AS TIMESTAMP) AS review_answered_at
 FROM raw_orders o LEFT JOIN raw_customers c USING(customer_id)
 LEFT JOIN items i USING(order_id) LEFT JOIN payments p USING(order_id)
 LEFT JOIN review_canonical r USING(order_id)
)
SELECT *,cast(date_trunc('month',purchased_at) AS DATE) AS purchase_month,
 review_score BETWEEN 1 AND 5 AS valid_review,
 CASE WHEN review_score BETWEEN 1 AND 5 THEN review_score<=2 END AS low_score,
 nullif(trim(coalesce(review_comment_message,'')),'') IS NOT NULL AS has_text,
 CASE WHEN order_status='delivered' AND delivered_at>=purchased_at AND estimated_at IS NOT NULL
 THEN cast(delivered_at AS DATE)>cast(estimated_at AS DATE) END AS is_late,
 CASE WHEN order_status='delivered' AND delivered_at>=purchased_at
 THEN date_diff('second',purchased_at,delivered_at)/86400.0 END AS delivery_days,
 CASE WHEN carrier_at>=purchased_at THEN date_diff('second',purchased_at,carrier_at)/86400.0 END AS pre_carrier_days,
 CASE WHEN delivered_at>=carrier_at THEN date_diff('second',carrier_at,delivered_at)/86400.0 END AS transit_days,
 CASE WHEN order_status='delivered' AND delivered_at>=purchased_at AND estimated_at IS NOT NULL
 THEN date_diff('day',cast(estimated_at AS DATE),cast(delivered_at AS DATE)) END AS delay_calendar_days
FROM typed;

CREATE OR REPLACE TABLE mart_monthly AS
SELECT purchase_month,count(*) AS orders,count(*) FILTER(WHERE order_status='delivered') AS delivered_orders,
 count(*) FILTER(WHERE valid_review) AS rated_orders,
 count(*) FILTER(WHERE low_score) AS low_score_orders,
 count(*) FILTER(WHERE valid_review AND has_text) AS text_rated_orders,
 count(is_late) AS delivery_eligible_orders,
 count(*) FILTER(WHERE is_late) AS late_orders,
 avg(cast(low_score AS INTEGER)) AS low_score_rate,
 avg(cast(is_late AS INTEGER)) AS late_rate,
 avg(delivery_days) AS avg_delivery_days
FROM fact_order GROUP BY purchase_month ORDER BY purchase_month;

-- Restrict category diagnosis to delivered, rated, single-category orders with usable delivery dates.
CREATE OR REPLACE VIEW diagnosis_population AS
SELECT * FROM fact_order WHERE category_count=1 AND single_category<>'unknown'
 AND valid_review AND is_late IS NOT NULL;

CREATE OR REPLACE TABLE mart_category AS
SELECT single_category AS category,count(*) AS rated_orders,
 sum(cast(low_score AS INTEGER)) AS low_score_orders,
 avg(cast(low_score AS INTEGER)) AS low_score_rate,
 count(*) FILTER(WHERE is_late) AS late_orders,
 avg(cast(is_late AS INTEGER)) AS late_rate,
 count(*) FILTER(WHERE is_late AND low_score) AS late_low,
 count(*) FILTER(WHERE NOT is_late) AS ontime_orders,
 count(*) FILTER(WHERE NOT is_late AND low_score) AS ontime_low,
 avg(delivery_days) AS avg_delivery_days
FROM diagnosis_population GROUP BY single_category;

CREATE OR REPLACE TABLE mart_seller AS
SELECT single_seller_id AS seller_id,count(*) AS rated_orders,
 sum(cast(low_score AS INTEGER)) AS low_score_orders,
 avg(cast(low_score AS INTEGER)) AS low_score_rate,
 avg(cast(is_late AS INTEGER)) AS late_rate
FROM fact_order WHERE seller_count=1 AND valid_review AND is_late IS NOT NULL
GROUP BY single_seller_id;
