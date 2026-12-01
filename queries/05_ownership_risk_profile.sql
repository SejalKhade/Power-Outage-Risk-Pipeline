-- Q5: Which ownership types carry the most reliability risk?
-- Business use: Policy decisions on utility regulation by ownership class
-- Roles: DA, BA

SELECT
    "Ownership",
    COUNT(*)                                                      AS total_utilities,
    ROUND(AVG("IEEE_AllEvents_SAIDI_min_per_yr"), 1)              AS avg_saidi,
    ROUND(AVG("IEEE_AllEvents_SAIFI_times_per_yr"), 2)            AS avg_saifi,
    SUM(CASE WHEN risk_category = 'High Risk' THEN 1 ELSE 0 END) AS high_risk_count,
    ROUND(
        100.0 * SUM(CASE WHEN risk_category = 'High Risk' THEN 1 ELSE 0 END) / COUNT(*), 1
    )                                                             AS high_risk_pct,
    ROUND(AVG(weather_event_count), 1)                           AS avg_storm_events,
    ROUND(SUM(estimated_annual_loss_usd) / 1e6, 1)              AS total_loss_m_usd,
    SUM(nerc_sla_breach_risk)                                    AS nerc_breaches
FROM read_parquet('data/gold/utility_features.parquet')
GROUP BY "Ownership"
HAVING COUNT(*) >= 3
ORDER BY high_risk_pct DESC;
