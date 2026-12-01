-- Q4: How does each NERC region compare on reliability vs the national average?
-- Business use: Regulatory benchmarking and compliance reporting
-- Roles: DA, BA

WITH national AS (
    SELECT
        AVG("IEEE_AllEvents_SAIDI_min_per_yr")   AS nat_avg_saidi,
        AVG("IEEE_AllEvents_SAIFI_times_per_yr") AS nat_avg_saifi
    FROM read_parquet('data/gold/utility_features.parquet')
)
SELECT
    u."NERC Region",
    COUNT(*)                                                      AS utilities,
    ROUND(AVG(u."IEEE_AllEvents_SAIDI_min_per_yr"), 1)            AS avg_saidi,
    ROUND(AVG(u."IEEE_AllEvents_SAIFI_times_per_yr"), 2)          AS avg_saifi,
    ROUND(AVG(u."IEEE_AllEvents_SAIDI_min_per_yr") - n.nat_avg_saidi, 1)
                                                                  AS saidi_vs_national,
    SUM(CASE WHEN u.risk_category = 'High Risk' THEN 1 ELSE 0 END) AS high_risk_count,
    ROUND(
        100.0 * SUM(CASE WHEN u.risk_category = 'High Risk' THEN 1 ELSE 0 END) / COUNT(*), 1
    )                                                             AS high_risk_pct,
    SUM(u.nerc_sla_breach_risk)                                   AS sla_breaches,
    ROUND(SUM(u.estimated_annual_loss_usd) / 1e6, 1)             AS total_loss_m_usd
FROM read_parquet('data/gold/utility_features.parquet') u
CROSS JOIN national n
GROUP BY u."NERC Region", n.nat_avg_saidi, n.nat_avg_saifi
ORDER BY avg_saidi DESC;
