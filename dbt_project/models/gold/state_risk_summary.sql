-- state_risk_summary: state-level aggregation for regulatory reporting
-- Source: utility_risk_summary (Gold)
-- Business use: state rankings, policy decisions, NERC reporting

{{
  config(
    materialized = 'table',
    description  = 'Gold layer: state-level risk aggregation for regulatory and executive reporting'
  )
}}

WITH utility AS (
    SELECT * FROM {{ ref('utility_risk_summary') }}
)

SELECT
    state,
    COUNT(*)                                                   AS total_utilities,
    SUM(CASE WHEN risk_category = 'High Risk' THEN 1 ELSE 0 END) AS high_risk_count,
    ROUND(
        100.0 * SUM(CASE WHEN risk_category = 'High Risk' THEN 1 ELSE 0 END) / COUNT(*), 1
    )                                                          AS high_risk_pct,
    ROUND(AVG(saidi_min_per_yr), 1)                            AS avg_saidi_min_per_yr,
    ROUND(AVG(saifi_times_per_yr), 2)                          AS avg_saifi_times_per_yr,
    SUM(weather_event_count)                                   AS total_storm_events,
    ROUND(SUM(storm_damage_m_usd), 1)                          AS total_storm_damage_m_usd,
    ROUND(SUM(est_annual_loss_m_usd), 1)                       AS total_est_loss_m_usd,
    SUM(nerc_sla_breach_risk)                                  AS nerc_breach_count,
    SUM(injuries_direct)                                       AS total_injuries,
    SUM(deaths_direct)                                         AS total_deaths,
    RANK() OVER (ORDER BY AVG(saidi_min_per_yr) DESC)          AS saidi_rank_worst_first

FROM utility
GROUP BY state
ORDER BY high_risk_pct DESC, avg_saidi_min_per_yr DESC
