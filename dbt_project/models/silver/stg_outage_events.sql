-- stg_outage_events: validated, typed, deduplicated outage events
-- Source: Bronze layer (raw CSV landed as Parquet)
-- Quarantine: rows outside the 50 US states are excluded

{{
  config(
    materialized = 'table',
    description  = 'Silver layer: typed, validated, deduplicated outage events for 50 US states'
  )
}}

WITH us_states AS (
    SELECT unnest([
        'AL','AK','AZ','AR','CA','CO','CT','DE','FL','GA','HI','ID','IL','IN','IA',
        'KS','KY','LA','ME','MD','MA','MI','MN','MS','MO','MT','NE','NV','NH','NJ',
        'NM','NY','NC','ND','OH','OK','OR','PA','RI','SC','SD','TN','TX','UT','VT',
        'VA','WA','WV','WI','WY'
    ]) AS state_code
),

bronze AS (
    SELECT *
    FROM read_parquet('../data/silver/outage_events.parquet')
),

validated AS (
    SELECT
        b."Utility Number"::BIGINT                              AS utility_number,
        b."Utility Name"                                        AS utility_name,
        b."State"                                               AS state,
        b."Ownership"                                           AS ownership,
        b."NERC Region"                                         AS nerc_region,
        b."County_Count"::DOUBLE                                AS county_count,
        b."IEEE_AllEvents_SAIDI_min_per_yr"::DOUBLE             AS saidi_min_per_yr,
        b."IEEE_AllEvents_SAIFI_times_per_yr"::DOUBLE           AS saifi_times_per_yr,
        b."IEEE_AllEvents_CAIDI_min_per_interruption"::DOUBLE   AS caidi_min_per_interruption,
        b."weather_event_count"::BIGINT                         AS weather_event_count,
        b."total_damage_usd"::DOUBLE                            AS total_damage_usd,
        b."INJURIES_DIRECT"::DOUBLE                             AS injuries_direct,
        b."DEATHS_DIRECT"::DOUBLE                               AS deaths_direct,
        b."human_impact_score"::DOUBLE                          AS human_impact_score,
        b."risk_score"::DOUBLE                                  AS risk_score,
        b."risk_category"                                       AS risk_category,
        b."estimated_annual_loss_usd"::DOUBLE                   AS estimated_annual_loss_usd,
        b."nerc_sla_breach_risk"::INTEGER                       AS nerc_sla_breach_risk,
        b."high_risk"::INTEGER                                  AS high_risk
    FROM bronze b
    INNER JOIN us_states u ON b."State" = u.state_code
    WHERE b."Utility Number" IS NOT NULL
      AND b."IEEE_AllEvents_SAIDI_min_per_yr" IS NOT NULL
)

SELECT * FROM validated
