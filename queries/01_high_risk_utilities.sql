-- Q1: Which utilities are highest risk and what is their economic impact?
-- Business use: Prioritize inspection and investment decisions
-- Roles: DA, DE, BA

SELECT
    "Utility Name",
    "State",
    "Ownership",
    "NERC Region",
    ROUND("IEEE_AllEvents_SAIDI_min_per_yr", 1)      AS saidi_min_per_yr,
    ROUND("IEEE_AllEvents_SAIFI_times_per_yr", 2)    AS saifi_times_per_yr,
    ROUND(risk_score, 4)                             AS risk_score,
    risk_category,
    ROUND(estimated_annual_loss_usd / 1e6, 2)        AS est_annual_loss_m_usd,
    weather_event_count,
    nerc_sla_breach_risk
FROM read_parquet('data/gold/utility_features.parquet')
WHERE risk_category = 'High Risk'
ORDER BY risk_score DESC
LIMIT 20;
