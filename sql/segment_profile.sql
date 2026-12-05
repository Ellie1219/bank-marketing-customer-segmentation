-- Customer segment profile for the term-deposit campaign.
-- Runs in DuckDB directly on the raw UCI file:
--   duckdb -c ".read sql/segment_profile.sql"
-- Segments = job x contact channel x outcome of the previous campaign.
-- Only segments with at least 200 customers are kept, so rates are stable.

WITH calls AS (
    SELECT
        job,
        contact,
        poutcome                         AS previous_outcome,
        CASE WHEN y = 'yes' THEN 1 ELSE 0 END AS subscribed
    FROM read_csv('data/bank-additional-full.csv', delim = ';', header = true)
    WHERE job <> 'unknown'
),
overall AS (
    SELECT AVG(subscribed) AS base_rate FROM calls
)
SELECT
    job,
    contact,
    previous_outcome,
    COUNT(*)                                        AS customers,
    SUM(subscribed)                                 AS subscribers,
    ROUND(AVG(subscribed), 3)                       AS subscription_rate,
    ROUND(AVG(subscribed) / MAX(o.base_rate), 2)    AS lift_vs_average
FROM calls
CROSS JOIN overall o
GROUP BY job, contact, previous_outcome
HAVING COUNT(*) >= 200
ORDER BY subscription_rate DESC;
