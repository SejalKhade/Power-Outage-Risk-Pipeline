-- Q2: Which states have the worst outage reliability and highest economic exposure?
-- Business use: State-level regulatory reporting and resource allocation
-- Roles: DA, BA

SELECT
    "State",
    COUNT(*)                                                      AS total_utilities,
    SUM(CASE WHEN risk_category = 'High Risk' THEN 1 ELSE 0 END) AS high_risk_count,
    ROUND(
        100.0 * SUM(CASE WHEN risk_category = 'High Risk' THEN 1 ELSE 0 END) / COUNT(*), 1
    )                                                             AS high_risk_pct,
    ROUND(AVG("IEEE_AllEvents_SAIDI_min_per_yr"), 1)              AS avg_saidi_min_per_yr,
    ROUND(AVG("IEEE_AllEvents_SAIFI_times_per_yr"), 2)            AS avg_saifi_times_per_yr,
    ROUND(SUM(estimated_annual_loss_usd) / 1e9, 2)               AS total_loss_b_usd,
    SUM(nerc_sla_breach_risk)                                     AS nerc_breach_count,
    SUM(weather_event_count)                                      AS total_storm_events
FROM read_parquet('data/gold/utility_features.parquet')
GROUP BY "State"
ORDER BY high_risk_pct DESC, avg_saidi_min_per_yr DESC
LIMIT 15;
