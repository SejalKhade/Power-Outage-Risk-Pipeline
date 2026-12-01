-- Q6: Which utilities drive the most economic loss and what should be prioritized?
-- Business use: ROI analysis for grid hardening investment decisions
-- Roles: DA, BA

SELECT
    "Utility Name",
    "State",
    "Ownership",
    risk_category,
    ROUND("IEEE_AllEvents_SAIDI_min_per_yr", 1)      AS saidi_min_per_yr,
    weather_event_count                              AS storm_events,
    ROUND(total_damage_usd / 1e6, 1)                 AS storm_damage_m_usd,
    ROUND(estimated_annual_loss_usd / 1e6, 2)        AS est_annual_loss_m_usd,
    ROUND(human_impact_score, 2)                     AS human_impact_score,
    CASE
        WHEN nerc_sla_breach_risk = 1 THEN 'YES — Exceeds 150 min/yr threshold'
        ELSE 'No breach'
    END                                              AS nerc_sla_status,
    -- Priority score: loss + storm damage + human impact combined
    ROUND(
        (estimated_annual_loss_usd / 1e6) * 0.5
        + (total_damage_usd / 1e6) * 0.3
        + human_impact_score * 10, 1
    )                                                AS investment_priority_score
FROM read_parquet('data/gold/utility_features.parquet')
WHERE estimated_annual_loss_usd > 0
ORDER BY investment_priority_score DESC
LIMIT 20;
