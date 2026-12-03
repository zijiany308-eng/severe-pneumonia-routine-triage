# Routine-Bloodwork Host-Response Triage, Recalibration, and Safety Monitoring in Severe Pneumonia

Python implementation and analysis scripts for:

> **Host-response triage, recalibration and safety monitoring in severe pneumonia from routine bloodwork across Chinese and US hospitals**  
> Zijian Yang, Chunlai Ma, and Mingquan Chen*  
> Huashan Hospital, Fudan University, Shanghai, China (`225211220079@m.fudan.edu.cn`, `mingquanchen@fudan.edu.cn`)

## Files

- `scap_opbm_core.py` — Cross-fitted `MAR-PPI++`, five-axis `Linear-OPBM`, `fANOVA-OPBM`, covariate-shift conformal quantiles, delayed-feedback Online Mondrian `ACI`, and hematologic relaxation rate.
- `01_transcriptomics_gains.py` — Leukocyte perturbation RNA-seq (`GSE112101`, `GSE85243`) and UK GAinS ICU pneumonia transcriptomics (`E-MTAB-4421`).
- `02_singlecell_lung_blood.py` — Sample-level pseudobulk analysis of bronchoalveolar (`GSE155249`) and peripheral blood (`GSE167363`) scRNA-seq.
- `03_singlecell_combat.py` — Donor-level multi-modal blood validation in `Oxford COMBAT` (Zenodo `6120249`) and Supplementary Fig. S1.
- `04_cohort_opbm_conformal.py` — Chinese four-campus and US `MIMIC-IV` ICU benchmarks, `VIF` checks, and `Online ACI` evaluation.
- `05_hospital_wide_recalibration.py` — Hospital-wide US `MIMIC-IV` validation (`N = 6,100`), `UB-65` and 3-organ `Lab-SOFA` comparators, fixed-specificity sensitivity/`NNS`, two-parameter Platt recalibration, and 9-variable fallback.
- `06_serial_filtering_stewardship.py` — Paired Day-0/Day-7 blood `IL-6` validation, 72-hour and Day-7 state-space filtering, and conformal assay stewardship.
- `07_plot_figures.py` — Reproduces main manuscript figures from saved summary tables.
- `extract_mimic4_pneumonia.sql` — PhysioNet `MIMIC-IV` v3.1 BigQuery cohort and laboratory extraction SQL.
- `bedside_calculator.html` — Standalone browser calculator for 9-variable bloodwork scoring, Platt recalibration, hematologic relaxation, and `ACI` threshold updates.

## Dependencies

Python 3.10+ with packages listed in `requirements.txt`:

```bash
pip install -r requirements.txt
export SCAP_STUDY_DIR=/path/to/study_directory
```

## License

MIT License.
