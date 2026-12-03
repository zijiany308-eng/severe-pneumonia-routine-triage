-- MIMIC-IV v3.1 cohort and baseline/serial laboratory query (BigQuery Standard SQL)
WITH pneu_adm AS (
  SELECT DISTINCT d.subject_id, d.hadm_id
  FROM `physionet-data.mimiciv_3_1_hosp.diagnoses_icd` d
  WHERE SAFE_CAST(d.seq_num AS INT64) <= 5
    AND (
      (d.icd_version = 9 AND REGEXP_CONTAINS(d.icd_code, r'^(48[0-6]|4870|48801|48811)'))
      OR (d.icd_version = 10 AND REGEXP_CONTAINS(d.icd_code, r'^(J1[2-8]|J100|J110|U071)'))
    )
),
excl_adm AS (
  SELECT DISTINCT hadm_id
  FROM `physionet-data.mimiciv_3_1_hosp.diagnoses_icd`
  WHERE (icd_version = 9 AND REGEXP_CONTAINS(icd_code, r'^(80[0-9]|85[0-4]|82[0-9]|1[4-9][0-9]|20[0-8]|V42|7100|446)'))
     OR (icd_version = 10 AND REGEXP_CONTAINS(icd_code, r'^(S0[26]|S72|C[0-9][0-9]|Z94|M32|M313)'))
),
cohort AS (
  SELECT
    p.subject_id, a.hadm_id, i.stay_id,
    p.gender,
    p.anchor_age + (EXTRACT(YEAR FROM a.admittime) - p.anchor_year) AS age,
    a.admittime, a.dischtime, i.intime, i.outtime,
    TIMESTAMP_DIFF(a.dischtime, a.admittime, HOUR) / 24.0 AS hosp_los_days,
    a.hospital_expire_flag AS in_hosp_death
  FROM pneu_adm pa
  JOIN `physionet-data.mimiciv_3_1_hosp.admissions` a ON pa.hadm_id = a.hadm_id
  JOIN `physionet-data.mimiciv_3_1_hosp.patients` p ON pa.subject_id = p.subject_id
  JOIN `physionet-data.mimiciv_3_1_icu.icustays` i ON pa.hadm_id = i.hadm_id
  LEFT JOIN excl_adm ex ON pa.hadm_id = ex.hadm_id
  WHERE ex.hadm_id IS NULL
    AND NOT REGEXP_CONTAINS(UPPER(a.admission_type), r'SURGICAL')
  QUALIFY ROW_NUMBER() OVER (PARTITION BY a.hadm_id ORDER BY i.intime ASC) = 1
),
labs_d1 AS (
  SELECT
    c.hadm_id,
    MIN(IF(le.itemid IN (51301,51300), le.valuenum, NULL)) AS wbc_min,
    APPROX_QUANTILES(IF(le.itemid IN (51301,51300), le.valuenum, NULL), 2)[OFFSET(1)] AS wbc,
    APPROX_QUANTILES(IF(le.itemid = 52075, le.valuenum, NULL), 2)[OFFSET(1)] AS abs_neut,
    APPROX_QUANTILES(IF(le.itemid = 51256, le.valuenum, NULL), 2)[OFFSET(1)] AS pct_neut,
    APPROX_QUANTILES(IF(le.itemid IN (51133,52769), le.valuenum, NULL), 2)[OFFSET(1)] AS abs_lymph,
    APPROX_QUANTILES(IF(le.itemid = 51244, le.valuenum, NULL), 2)[OFFSET(1)] AS pct_lymph,
    APPROX_QUANTILES(IF(le.itemid = 52074, le.valuenum, NULL), 2)[OFFSET(1)] AS abs_mono,
    APPROX_QUANTILES(IF(le.itemid = 51254, le.valuenum, NULL), 2)[OFFSET(1)] AS pct_mono,
    APPROX_QUANTILES(IF(le.itemid = 52069, le.valuenum, NULL), 2)[OFFSET(1)] AS abs_eos,
    APPROX_QUANTILES(IF(le.itemid = 51200, le.valuenum, NULL), 2)[OFFSET(1)] AS pct_eos,
    APPROX_QUANTILES(IF(le.itemid = 51279, le.valuenum, NULL), 2)[OFFSET(1)] AS rbc,
    APPROX_QUANTILES(IF(le.itemid IN (51222,50811), le.valuenum, NULL), 2)[OFFSET(1)] AS hb_g_dl,
    APPROX_QUANTILES(IF(le.itemid = 51277, le.valuenum, NULL), 2)[OFFSET(1)] AS rdw,
    MIN(IF(le.itemid = 51265, le.valuenum, NULL)) AS plt_min,
    APPROX_QUANTILES(IF(le.itemid = 51265, le.valuenum, NULL), 2)[OFFSET(1)] AS plt,
    APPROX_QUANTILES(IF(le.itemid = 50862, le.valuenum, NULL), 2)[OFFSET(1)] AS albumin_g_dl,
    APPROX_QUANTILES(IF(le.itemid = 50976, le.valuenum, NULL), 2)[OFFSET(1)] AS tot_prot_g_dl,
    MAX(IF(le.itemid = 50885, le.valuenum, NULL)) AS bili_total_mg_dl,
    APPROX_QUANTILES(IF(le.itemid = 50861, le.valuenum, NULL), 2)[OFFSET(1)] AS alt,
    APPROX_QUANTILES(IF(le.itemid = 50878, le.valuenum, NULL), 2)[OFFSET(1)] AS ast,
    MAX(IF(le.itemid = 50912, le.valuenum, NULL)) AS creat_mg_dl,
    MAX(IF(le.itemid = 51006, le.valuenum, NULL)) AS bun_mg_dl,
    APPROX_QUANTILES(IF(le.itemid IN (50931,50809), le.valuenum, NULL), 2)[OFFSET(1)] AS glucose_mg_dl,
    APPROX_QUANTILES(IF(le.itemid = 50954, le.valuenum, NULL), 2)[OFFSET(1)] AS ldh,
    APPROX_QUANTILES(IF(le.itemid = 51274, le.valuenum, NULL), 2)[OFFSET(1)] AS pt,
    APPROX_QUANTILES(IF(le.itemid = 51237, le.valuenum, NULL), 2)[OFFSET(1)] AS inr,
    APPROX_QUANTILES(IF(le.itemid = 51275, le.valuenum, NULL), 2)[OFFSET(1)] AS ptt,
    APPROX_QUANTILES(IF(le.itemid = 51214, le.valuenum, NULL), 2)[OFFSET(1)] AS fib_mg_dl,
    APPROX_QUANTILES(IF(le.itemid IN (50915,51196), le.valuenum, NULL), 2)[OFFSET(1)] AS ddimer_ng_ml,
    MIN(IF(le.itemid = 50821, le.valuenum, NULL)) AS pao2_min,
    MAX(IF(le.itemid = 50816, le.valuenum, NULL)) AS bg_fio2_max,
    MIN(IF(le.itemid = 50820, le.valuenum, NULL)) AS ph_min,
    MAX(IF(le.itemid = 50813, le.valuenum, NULL)) AS lactate_max
  FROM cohort c
  JOIN `physionet-data.mimiciv_3_1_hosp.labevents` le ON c.hadm_id = le.hadm_id
  WHERE le.charttime BETWEEN TIMESTAMP_SUB(c.intime, INTERVAL 24 HOUR) AND TIMESTAMP_ADD(c.intime, INTERVAL 24 HOUR)
    AND le.valuenum IS NOT NULL
  GROUP BY c.hadm_id
),
labs_d7 AS (
  SELECT
    c.hadm_id,
    APPROX_QUANTILES(IF(le.itemid IN (51301,51300), le.valuenum, NULL), 2)[OFFSET(1)] AS wbc_d7,
    APPROX_QUANTILES(IF(le.itemid = 52075, le.valuenum, NULL), 2)[OFFSET(1)] AS abs_neut_d7,
    APPROX_QUANTILES(IF(le.itemid = 51256, le.valuenum, NULL), 2)[OFFSET(1)] AS pct_neut_d7,
    APPROX_QUANTILES(IF(le.itemid IN (51133,52769), le.valuenum, NULL), 2)[OFFSET(1)] AS abs_lymph_d7,
    APPROX_QUANTILES(IF(le.itemid = 51244, le.valuenum, NULL), 2)[OFFSET(1)] AS pct_lymph_d7,
    APPROX_QUANTILES(IF(le.itemid = 51265, le.valuenum, NULL), 2)[OFFSET(1)] AS plt_d7
  FROM cohort c
  JOIN `physionet-data.mimiciv_3_1_hosp.labevents` le ON c.hadm_id = le.hadm_id
  WHERE le.charttime BETWEEN TIMESTAMP_ADD(c.intime, INTERVAL 5 DAY) AND TIMESTAMP_ADD(c.intime, INTERVAL 8 DAY)
    AND le.valuenum IS NOT NULL
  GROUP BY c.hadm_id
),
vitals_d1 AS (
  SELECT
    c.stay_id,
    APPROX_QUANTILES(IF(ce.itemid = 220045, ce.valuenum, NULL), 2)[OFFSET(1)] AS heart_rate,
    APPROX_QUANTILES(IF(ce.itemid IN (220210,224690), ce.valuenum, NULL), 2)[OFFSET(1)] AS resp_rate,
    APPROX_QUANTILES(IF(ce.itemid IN (220179,220050), ce.valuenum, NULL), 2)[OFFSET(1)] AS sbp,
    APPROX_QUANTILES(IF(ce.itemid IN (220180,220051), ce.valuenum, NULL), 2)[OFFSET(1)] AS dbp,
    MIN(IF(ce.itemid IN (220181,220052), ce.valuenum, NULL)) AS map_min,
    APPROX_QUANTILES(IF(ce.itemid = 223762, ce.valuenum, IF(ce.itemid = 223761, (ce.valuenum - 32.0)*5.0/9.0, NULL)), 2)[OFFSET(1)] AS temp_c,
    MIN(IF(ce.itemid = 220277, ce.valuenum, NULL)) AS spo2_min,
    MAX(IF(ce.itemid = 223835, ce.valuenum, NULL)) AS chart_fio2_max,
    MIN(IF(ce.itemid = 220739, ce.valuenum, NULL)) AS gcs_eye_min,
    MIN(IF(ce.itemid = 223900, ce.valuenum, NULL)) AS gcs_verbal_min,
    MIN(IF(ce.itemid = 223901, ce.valuenum, NULL)) AS gcs_motor_min
  FROM cohort c
  JOIN `physionet-data.mimiciv_3_1_icu.chartevents` ce ON c.stay_id = ce.stay_id
  WHERE ce.charttime BETWEEN TIMESTAMP_SUB(c.intime, INTERVAL 6 HOUR) AND TIMESTAMP_ADD(c.intime, INTERVAL 24 HOUR)
    AND ce.valuenum IS NOT NULL
  GROUP BY c.stay_id
),
vent_vaso AS (
  SELECT
    c.stay_id,
    MAX(IF(pe.itemid = 225792, 1, 0)) AS imv_any,
    MAX(IF(pe.itemid = 225792 AND pe.starttime <= TIMESTAMP_ADD(c.intime, INTERVAL 24 HOUR), 1, 0)) AS imv_24h
  FROM cohort c
  LEFT JOIN `physionet-data.mimiciv_3_1_icu.procedureevents` pe ON c.stay_id = pe.stay_id
  GROUP BY c.stay_id
),
vaso_d1 AS (
  SELECT
    c.stay_id,
    MAX(IF(ie.itemid IN (221906,221289,221662,221653,221749,222315), 1, 0)) AS vasopressor_24h
  FROM cohort c
  LEFT JOIN `physionet-data.mimiciv_3_1_icu.inputevents` ie
    ON c.stay_id = ie.stay_id
   AND ie.starttime <= TIMESTAMP_ADD(c.intime, INTERVAL 24 HOUR)
  GROUP BY c.stay_id
)
SELECT
  c.*, l1.* EXCEPT(hadm_id), l7.* EXCEPT(hadm_id), v1.* EXCEPT(stay_id), vv.imv_any, vv.imv_24h, vd.vasopressor_24h
FROM cohort c
LEFT JOIN labs_d1 l1 ON c.hadm_id = l1.hadm_id
LEFT JOIN labs_d7 l7 ON c.hadm_id = l7.hadm_id
LEFT JOIN vitals_d1 v1 ON c.stay_id = v1.stay_id
LEFT JOIN vent_vaso vv ON c.stay_id = vv.stay_id
LEFT JOIN vaso_d1 vd ON c.stay_id = vd.stay_id;
