-- Q3: Does storm exposure predict outage risk? What is the relationship?
-- Business use: Justify weather-hardening investments to regulators
-- Roles: DA, BA, DS

SELECT
    CASE
        WHEN weather_event_count = 0        THEN '0 — No storms'
        WHEN weather_event_count BETWEEN 1  AND 10  THEN '1–10 storms'
        WHEN weather_event_count BETWEEN 11 AND 30  THEN '11–30 storms'
        WHEN weather_event_count BETWEEN 31 AND 60  THEN '31–60 storms'
        ELSE '60+ storms'
    END                                                           AS storm_exposure_bucket,
    COUNT(*)                                                      AS utilities,
    ROUND(AVG("IEEE_AllEvents_SAIDI_min_per_yr"), 1)              AS avg_saidi,
    ROUND(AVG(risk_score), 4)                                     AS avg_risk_score,
    SUM(CASE WHEN risk_category = 'High Risk' THEN 1 ELSE 0 END) AS high_risk_count,
    ROUND(
        100.0 * SUM(CASE WHEN risk_category = 'High Risk' THEN 1 ELSE 0 END) / COUNT(*), 1
    )                                                             AS high_risk_pct,
    ROUND(SUM(total_damage_usd) / 1e6, 1)                        AS total_damage_m_usd
FROM read_parquet('data/gold/utility_features.parquet')
GROUP BY storm_exposure_bucket
ORDER BY avg_risk_score DESC;
