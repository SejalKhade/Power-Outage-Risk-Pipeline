# Business Requirements Document (BRD)
## Power Outage Risk Analysis Pipeline

**Project:** Power Outage Risk Analysis Pipeline
**Author:** Sejal Khade — MS Data Science, University of Texas at Arlington
**Version:** 1.0
**Date:** December 2026
**Status:** Delivered

---

## 1. Executive Summary

Electric utilities in the United States are required to report annual reliability metrics (SAIDI and SAIFI) to the Energy Information Administration. However, no existing tool correlates these reliability metrics with actual storm exposure at the utility level to identify which utilities are at highest risk of service failure.

This project delivers an end-to-end data pipeline and analytics platform that:
- Identifies the **336 highest-risk utilities** out of 1,677 across all 50 states
- Quantifies **$74.5B in estimated annual economic loss** from poor reliability
- Flags **391 utilities exceeding the NERC SAIDI threshold** of 150 min/yr
- Proves that storm exposure improves risk prediction by **+54% ROC-AUC**

---

## 2. Business Problem

### 2.1 Problem Statement
Utility regulators, grid operators, and investment analysts lack a data-driven way to:
1. Rank utilities by outage risk using both reliability data and weather exposure
2. Quantify the economic cost of poor reliability at the utility level
3. Identify which NERC regions and ownership types carry the most systemic risk

### 2.2 Business Impact
| Impact Area | Current State | Target State |
|---|---|---|
| Risk identification | Manual, subjective | ML-driven, ranked list |
| Economic loss visibility | Unknown at utility level | Quantified per utility |
| NERC compliance tracking | Spreadsheet-based | Automated flagging |
| Storm-reliability correlation | Not measured | Proven, quantified |

---

## 3. Stakeholders

| Stakeholder | Role | Interest |
|---|---|---|
| Grid Operations Team | Primary user | Identify utilities for inspection priority |
| Regulatory Affairs | Secondary user | NERC compliance reporting |
| Finance / Investment | Secondary user | Economic loss quantification |
| State Energy Commissions | External | State-level risk reporting |
| Data Engineering Team | Technical owner | Pipeline maintenance |

---

## 4. Functional Requirements

### 4.1 Data Pipeline
| ID | Requirement | Priority |
|---|---|---|
| FR-01 | Ingest EIA-861 reliability data (SAIDI, SAIFI) annually | High |
| FR-02 | Ingest NOAA Storm Events data for the same year | High |
| FR-03 | Join datasets at utility × storm-event grain | High |
| FR-04 | Quarantine invalid records with reason codes | High |
| FR-05 | Produce one aggregated row per utility (1,677 utilities) | High |
| FR-06 | Write a run manifest with row counts and source file hash | Medium |
| FR-07 | Support re-runs without overwriting previous batches | Medium |

### 4.2 Risk Model
| ID | Requirement | Priority |
|---|---|---|
| FR-08 | Classify utilities as High / Medium / Low Risk | High |
| FR-09 | High Risk = top 20% by composite SAIDI+SAIFI percentile rank | High |
| FR-10 | ML model must achieve ROC-AUC > 0.65 on test set | High |
| FR-11 | Detect and remove data leakage before production | High |
| FR-12 | Track all experiments in MLflow | Medium |

### 4.3 Analytics & Reporting
| ID | Requirement | Priority |
|---|---|---|
| FR-13 | Interactive dashboard filterable by state, ownership, NERC region | High |
| FR-14 | Display KPIs: total utilities, high risk count, avg SAIDI, economic loss | High |
| FR-15 | REST API endpoint returning risk label + probability per utility | High |
| FR-16 | SQL queries for state, NERC, ownership-level analysis | Medium |
| FR-17 | Power BI dashboard for non-technical stakeholders | Medium |

### 4.4 Cloud & Storage
| ID | Requirement | Priority |
|---|---|---|
| FR-18 | Publish Bronze/Silver/Gold layers to Amazon S3 | High |
| FR-19 | Make layers queryable in AWS Athena | High |
| FR-20 | Encrypt all S3 objects at rest (AES256) | High |
| FR-21 | Verify upload integrity after each transfer | High |

---

## 5. Non-Functional Requirements

| ID | Requirement | Target |
|---|---|---|
| NFR-01 | Pipeline runtime for 3.4M rows | < 2 minutes on single machine |
| NFR-02 | Data quality gate | Fail run if > 1% rows quarantined |
| NFR-03 | Test coverage | ≥ 20 automated tests in CI |
| NFR-04 | API response time | < 500ms per prediction |
| NFR-05 | Dashboard availability | 99% uptime via HF Spaces |
| NFR-06 | Auditability | Every run traceable via manifest + batch ID |

---

## 6. Data Sources

| Source | Owner | Update Frequency | Volume |
|---|---|---|---|
| EIA-861 Annual Electric Power Industry Report | US Energy Information Administration | Annual | ~1,700 utilities |
| NOAA Storm Events Database | National Centers for Environmental Information | Monthly updates | ~100K events/year |

---

## 7. Assumptions & Constraints

**Assumptions:**
- Risk label (High/Medium/Low) is derived from SAIDI+SAIFI percentile ranks, not forecasted outage events
- Storm exposure is aggregated annually — no intra-year seasonality modeled
- Utility coordinates are approximated at state centroid level (EIA-861 does not provide GPS coordinates)

**Constraints:**
- Raw data is 1.5 GB — not stored in the repository
- Model predicts relative reliability risk, not individual outage probability
- Current scope: one year of data (2024); multi-year trending is a future phase

---

## 8. Acceptance Criteria

| Criterion | Result |
|---|---|
| Pipeline processes 3.4M rows without errors | ✅ PASS |
| Row counts match across Bronze → Silver → Gold | ✅ PASS (identity check) |
| Quality gate correctly blocks dirty batches | ✅ PASS (tested in CI) |
| ML model ROC-AUC > 0.65 | ✅ 0.667 |
| Data leakage removed | ✅ ROC-AUC corrected 1.0 → 0.667 |
| S3 upload verified against manifest | ✅ PASS (Athena row counts match) |
| Dashboard live and accessible | ✅ [Live on HF Spaces](https://sejjjallll-power-outage-risk-dashboard.hf.space) |
| API returns predictions | ✅ FastAPI /predict endpoint |
| CI passes on every commit | ✅ GitHub Actions |

---

## 9. Out of Scope

- Real-time / streaming outage data
- Individual customer-level outage prediction
- Multi-year trend analysis
- Financial forecasting beyond rough economic loss estimate
- Integration with utility SCADA systems

---

## 10. Future Enhancements

| Phase | Enhancement |
|---|---|
| Phase 2 | Multi-year trending (2020–2024) |
| Phase 2 | Streaming pipeline for real-time storm alerts (Kafka) |
| Phase 3 | Model monitoring and drift detection |
| Phase 3 | dbt transformation layer |
| Phase 4 | Customer-level impact scoring |
