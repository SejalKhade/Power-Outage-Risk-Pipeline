-- utility_risk_summary: one row per utility with risk classification
-- Source: Silver layer (stg_outage_events)
-- Business use: risk ranking, regulatory reporting, investment prioritization

{{
  config(
    materialized = 'table',
    description  = 'Gold layer: one row per utility with risk scores, economic impact and storm exposure'
  )
}}

WITH silver AS (
    SELECT * FROM {{ ref('stg_outage_events') }}
),

national_avg AS (
    SELECT
        AVG(saidi_min_per_yr)   AS nat_avg_saidi,
        AVG(saifi_times_per_yr) AS nat_avg_saifi
    FROM silver
),

enriched AS (
    SELECT
        s.utility_number,
        s.utility_name,
        s.state,
        s.ownership,
        s.nerc_region,
        s.county_count,

        -- Reliability metrics
        ROUND(s.saidi_min_per_yr,  1)  AS saidi_min_per_yr,
        ROUND(s.saifi_times_per_yr, 2) AS saifi_times_per_yr,
        ROUND(s.caidi_min_per_interruption, 1) AS caidi_min_per_interruption,

        -- vs national average
        ROUND(s.saidi_min_per_yr - n.nat_avg_saidi, 1)  AS saidi_vs_national_avg,
        CASE
            WHEN s.saidi_min_per_yr > n.nat_avg_saidi THEN 'Above Average'
            ELSE 'Below Average'
        END AS saidi_national_comparison,

        -- Storm exposure
        s.weather_event_count,
        ROUND(s.total_damage_usd / 1e6, 2)  AS storm_damage_m_usd,
        s.injuries_direct,
        s.deaths_direct,
        ROUND(s.human_impact_score, 2)       AS human_impact_score,

        -- Risk classification
        ROUND(s.risk_score, 4)               AS risk_score,
        s.risk_category,
        s.high_risk,
        s.nerc_sla_breach_risk,

        -- Economic impact
        ROUND(s.estimated_annual_loss_usd / 1e6, 2) AS est_annual_loss_m_usd,

        -- Investment priority score (composite)
        ROUND(
            (s.estimated_annual_loss_usd / 1e6) * 0.5
            + (s.total_damage_usd / 1e6) * 0.3
            + s.human_impact_score * 10,
        1) AS investment_priority_score,

        -- Risk tier rank within state
        RANK() OVER (PARTITION BY s.state ORDER BY s.risk_score DESC) AS risk_rank_in_state,

        -- SAIDI category
        CASE
            WHEN s.saidi_min_per_yr < 100  THEN 'Low (<100 min/yr)'
            WHEN s.saidi_min_per_yr < 200  THEN 'Moderate (100-200)'
            WHEN s.saidi_min_per_yr < 400  THEN 'High (200-400)'
            ELSE 'Critical (400+)'
        END AS saidi_category

    FROM silver s
    CROSS JOIN national_avg n
)

SELECT * FROM enriched
ORDER BY risk_score DESC
