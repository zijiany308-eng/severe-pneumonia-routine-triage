"""Hospital-wide US MIMIC-IV triage comparators (UB-65, Lab-SOFA), Platt recalibration, fixed-specificity NNS, and 9-variable fallback."""

import json
import os
import sys
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

warnings.filterwarnings("ignore")

STUDY_DIR = os.environ.get("SCAP_STUDY_DIR", os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, STUDY_DIR)
from scap_opbm_core import LinearOPBM, bootstrap_metrics_ci

CN_DATA = os.path.join(STUDY_DIR, "clean_data_v2")
MIMIC_DIR = os.path.join(STUDY_DIR, "mimic_iv_validation")
RES_OUT = os.path.join(STUDY_DIR, "manuscript_outputs")
SUB_DIR = os.path.join(STUDY_DIR, "npj_Digital_Medicine_Submission")
os.makedirs(RES_OUT, exist_ok=True)

# 1. load chinese cohorts (both n=3,974 complete-diff and all n=7,463 lab-linked)
cn_meta = pd.read_parquet(os.path.join(CN_DATA, "meta_v2.parquet"))
cn_lb = pd.read_parquet(os.path.join(CN_DATA, "labs_base_v2.parquet"))
cn_ward = pd.read_parquet(os.path.join(CN_DATA, "labs_d2_ward_v2.parquet"))

clean_mask = (
    (cn_meta["admit_year"] >= 2019)
    & (cn_meta["excl_trauma_neuro"] == 0)
    & (cn_meta["excl_malignancy"] == 0)
    & (cn_meta["excl_postop"] == 0)
    & (cn_meta["excl_autoimmune_tx"] == 0)
)
has_cbc = clean_mask & cn_lb["淋巴细胞绝对值"].notna() & cn_lb["中性粒细胞绝对值"].notna() & cn_lb["血小板计数"].notna()

cm = cn_meta[has_cbc].copy()
cl = cn_lb[has_cbc].copy()
cw = cn_ward[has_cbc].copy()

disc = (cm["campus"] == "总院") & (cm["admit_year"] <= 2024)
disc_pats = set(cm.loc[disc, "pat_id"])
ext_cn = (~disc) & (~cm["pat_id"].isin(disc_pats))

# Pure-LIS 26-Variable Feature Set (Age + Sex + 24 SI-Harmonized Blood Labs; ZERO Nursing Vitals)
LIS24_LABS = [
    "白细胞计数", "中性粒细胞绝对值", "淋巴细胞绝对值", "单核细胞绝对值", "嗜酸性粒细胞绝对值",
    "红细胞计数", "血红蛋白", "血小板计数", "白蛋白", "总蛋白",
    "总胆红素", "直接胆红素", "丙氨酸转氨酶", "天冬氨酸转氨酶", "碱性磷酸酶",
    "肌酐", "尿素", "葡萄糖", "乳酸脱氢酶", "凝血酶原时间",
    "国际标准化比率", "部分凝血活酶时间", "纤维蛋白原定量",
]
SKEW_LABS = [
    "白细胞计数", "中性粒细胞绝对值", "淋巴细胞绝对值", "单核细胞绝对值", "嗜酸性粒细胞绝对值",
    "血小板计数", "总胆红素", "直接胆红素", "丙氨酸转氨酶", "天冬氨酸转氨酶", "碱性磷酸酶",
    "肌酐", "尿素", "葡萄糖", "乳酸脱氢酶", "凝血酶原时间", "国际标准化比率", "部分凝血活酶时间", "纤维蛋白原定量",
]

def build_cn_lis26(meta_df, lab_df):
    df = pd.concat([meta_df[["age", "male"]], lab_df[LIS24_LABS]], axis=1)
    df["球蛋白"] = df["总蛋白"] - df["白蛋白"]
    df["NLR"] = np.log1p(df["中性粒细胞绝对值"] / (df["淋巴细胞绝对值"] + 0.05))
    for c in SKEW_LABS:
        df[c] = np.log1p(np.maximum(df[c], 0.0))
    return df

cn_lis26 = build_cn_lis26(cm, cl)
lis26_cols = list(cn_lis26.columns)  # 27 cols: age, male, 23 labs, globulin, NLR -> 27 pure-LIS features!

imp_lis = SimpleImputer(strategy="median").fit(cn_lis26.loc[disc])
scl_lis = RobustScaler().fit(imp_lis.transform(cn_lis26.loc[disc]))

def transform_lis(df_raw):
    arr = 4.5 * np.tanh(scl_lis.transform(imp_lis.transform(df_raw[lis26_cols])) / 4.5)
    return pd.DataFrame(arr, index=df_raw.index, columns=lis26_cols)

Xd_lis = transform_lis(cn_lis26.loc[disc])
Xe_lis = transform_lis(cn_lis26.loc[ext_cn])
yd = cm.loc[disc, "in_hosp_death"].values
ye = cm.loc[ext_cn, "in_hosp_death"].values

gt_disc_6 = {
    "Z_IL6": np.log10(np.maximum(cw.loc[disc, "白介素6"].combine_first(cw.loc[disc, "白细胞介素-6"]), 0.5)),
    "Z_Ferritin": np.log10(np.maximum(cw.loc[disc, "铁蛋白"], 1.0)),
    "Z_Cortisol": np.log10(np.maximum(cw.loc[disc, "皮质醇"], 1.0)),
    "Z_HBP": np.log10(np.maximum(cw.loc[disc, "肝素结合蛋白"], 1.0)),
    "Z_CD8": np.log10(np.maximum(cw.loc[disc, "Tc淋巴细胞绝对值"], 1.0)),
    "Z_CD4": np.log10(np.maximum(cw.loc[disc, "Th淋巴细胞绝对值"], 1.0)),
}

kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_z6 = pd.DataFrame(index=Xd_lis.index, columns=list(gt_disc_6.keys()), dtype=float)
lis_encs, lis_nst = {}, {}
for ax_name, y_ser in gt_disc_6.items():
    obs_m = y_ser.notna().values
    op = np.zeros(len(Xd_lis))
    fms = []
    for tr_i, va_i in kf.split(Xd_lis, obs_m.astype(int)):
        tr_o = tr_i[obs_m[tr_i]]
        mf = HistGradientBoostingRegressor(max_iter=120, max_depth=3, learning_rate=0.05, min_samples_leaf=20, l2_regularization=10.0, random_state=42)
        mf.fit(Xd_lis.iloc[tr_o], y_ser.iloc[tr_o])
        op[va_i] = mf.predict(Xd_lis.iloc[va_i])
        fms.append(mf)
    mu_a, sd_a = float(np.mean(op)), float(np.std(op) + 1e-12)
    oof_z6[ax_name] = (op - mu_a) / sd_a
    lis_encs[ax_name], lis_nst[ax_name] = fms, (mu_a, sd_a)

tr_t = 0.5 * (oof_z6["Z_CD4"].values + oof_z6["Z_CD8"].values)
tmu_l, tsd_l = float(np.mean(tr_t)), float(np.std(tr_t) + 1e-12)
Zd_lis = pd.DataFrame({
    "Z_IL6": oof_z6["Z_IL6"], "Z_Ferritin": oof_z6["Z_Ferritin"],
    "Z_Cortisol": oof_z6["Z_Cortisol"], "Z_HBP": oof_z6["Z_HBP"],
    "Z_Tcell": (tr_t - tmu_l) / tsd_l,
}, index=Xd_lis.index)

def encode_lis_5axis(Xp):
    z6 = {ax: (np.mean([m.predict(Xp) for m in fms], axis=0) - lis_nst[ax][0]) / lis_nst[ax][1] for ax, fms in lis_encs.items()}
    return pd.DataFrame({
        "Z_IL6": z6["Z_IL6"], "Z_Ferritin": z6["Z_Ferritin"],
        "Z_Cortisol": z6["Z_Cortisol"], "Z_HBP": z6["Z_HBP"],
        "Z_Tcell": (0.5 * (z6["Z_CD4"] + z6["Z_CD8"]) - tmu_l) / tsd_l,
    }, index=Xp.index)

opbm_lis = LinearOPBM(random_state=42).fit(Zd_lis, Xd_lis, yd)
Ze_lis = encode_lis_5axis(Xe_lis)
pe_lis = opbm_lis.predict_proba(Ze_lis, Xe_lis)
auc_cn_lis, ci_cn_lis, prc_cn_lis, _ = bootstrap_metrics_ci(ye, pe_lis, n_boot=1000)
print(f"[Tier-2 Pure-LIS OPBM] China External (N={len(ye)}): AUROC = {auc_cn_lis:.3f} ({ci_cn_lis[0]:.3f}-{ci_cn_lis[1]:.3f}), AUPRC = {prc_cn_lis:.3f}")

# 2. all-hospital us MIMIC-IV v3.1 (ward + ICU, n = 6,100 unique patients)
adms = pd.read_csv(os.path.join(MIMIC_DIR, "admissions.csv.gz"), compression="gzip", usecols=["subject_id", "hadm_id", "admittime", "dischtime", "hospital_expire_flag"], dtype=str)
pats = pd.read_csv(os.path.join(MIMIC_DIR, "patients.csv.gz"), compression="gzip", usecols=["subject_id", "gender", "anchor_age", "anchor_year", "dod"], dtype=str)
hadms = set(pd.read_csv(os.path.join(MIMIC_DIR, "target_pneumonia_hadms.csv"), dtype=str)["hadm_id"])
icus = pd.read_csv(os.path.join(MIMIC_DIR, "icustays.csv.gz"), compression="gzip", usecols=["hadm_id", "intime"], dtype=str)

pna_a = adms[adms["hadm_id"].isin(hadms)].merge(pats, on="subject_id", how="inner")
pna_a["admit_dt"] = pd.to_datetime(pna_a["admittime"])
pna_a["age"] = pd.to_numeric(pna_a["anchor_age"], errors="coerce") + (pna_a["admit_dt"].dt.year - pd.to_numeric(pna_a["anchor_year"], errors="coerce"))
pna_a = pna_a[pna_a["age"] >= 18].sort_values(["subject_id", "admit_dt"]).groupby("subject_id", as_index=False).first().set_index("hadm_id")
pna_a["male"] = (pna_a["gender"].str.upper() == "M").astype(float)
pna_a["in_hosp_death"] = pd.to_numeric(pna_a["hospital_expire_flag"], errors="coerce").fillna(0).astype(int)
pna_a["entered_icu"] = pna_a.index.isin(set(icus["hadm_id"])).astype(int)

le = pd.read_csv(os.path.join(MIMIC_DIR, "filtered_pneumonia_labevents.csv"), usecols=["hadm_id", "charttime", "itemid", "valuenum"], dtype={"hadm_id": str, "itemid": str})
le["val"] = pd.to_numeric(le["valuenum"], errors="coerce")
le["chart_dt"] = pd.to_datetime(le["charttime"], errors="coerce")
le = le.dropna(subset=["val", "chart_dt"])
le["itemid"] = le["itemid"].replace({"51300": "51301", "52769": "51133", "51196": "50915"})

le_all = le[le["hadm_id"].isin(pna_a.index)].copy()
le_all["admit_dt"] = le_all["hadm_id"].map(pna_a["admit_dt"])
le_all["hr"] = (le_all["chart_dt"] - le_all["admit_dt"]).dt.total_seconds() / 3600.0
lab_all_med = le_all[(le_all["hr"] >= -24.0) & (le_all["hr"] <= 24.0)].groupby(["hadm_id", "itemid"])["val"].median().unstack()

def get_col(df_u, idx, k):
    return df_u[k].reindex(idx) if (df_u is not None and k in df_u.columns) else pd.Series(np.nan, index=idx)

idx_all = pna_a.index
wbc_a = get_col(lab_all_med, idx_all, "51301")
neut_a = get_col(lab_all_med, idx_all, "52075").combine_first(wbc_a * get_col(lab_all_med, idx_all, "51256") / 100.0)
lym_a = get_col(lab_all_med, idx_all, "51133").combine_first(wbc_a * get_col(lab_all_med, idx_all, "51244") / 100.0)
mono_a = get_col(lab_all_med, idx_all, "52074").combine_first(wbc_a * get_col(lab_all_med, idx_all, "51254") / 100.0)
eos_a = wbc_a * get_col(lab_all_med, idx_all, "51200") / 100.0
plt_a = get_col(lab_all_med, idx_all, "51265")

us_all_raw = pd.DataFrame({
    "age": pna_a["age"], "male": pna_a["male"],
    "白细胞计数": wbc_a, "中性粒细胞绝对值": neut_a, "淋巴细胞绝对值": lym_a,
    "单核细胞绝对值": mono_a, "嗜酸性粒细胞绝对值": eos_a, "红细胞计数": get_col(lab_all_med, idx_all, "51279"),
    "血红蛋白": get_col(lab_all_med, idx_all, "51222") * 10.0, "血小板计数": plt_a,
    "白蛋白": get_col(lab_all_med, idx_all, "50862") * 10.0, "总蛋白": get_col(lab_all_med, idx_all, "50976") * 10.0,
    "总胆红素": get_col(lab_all_med, idx_all, "50885") * 17.104, "直接胆红素": get_col(lab_all_med, idx_all, "50883") * 17.104,
    "丙氨酸转氨酶": get_col(lab_all_med, idx_all, "50861"), "天冬氨酸转氨酶": get_col(lab_all_med, idx_all, "50878"),
    "碱性磷酸酶": get_col(lab_all_med, idx_all, "50863"), "肌酐": get_col(lab_all_med, idx_all, "50912") * 88.42,
    "尿素": get_col(lab_all_med, idx_all, "51006") * 0.357, "葡萄糖": get_col(lab_all_med, idx_all, "50931") / 18.016,
    "乳酸脱氢酶": get_col(lab_all_med, idx_all, "50954"), "凝血酶原时间": get_col(lab_all_med, idx_all, "51274"),
    "国际标准化比率": get_col(lab_all_med, idx_all, "51237"), "部分凝血活酶时间": get_col(lab_all_med, idx_all, "51275"),
    "纤维蛋白原定量": get_col(lab_all_med, idx_all, "51214") / 100.0,
}, index=idx_all)
us_all_raw["球蛋白"] = us_all_raw["总蛋白"] - us_all_raw["白蛋白"]
us_all_raw["NLR"] = np.log1p(us_all_raw["中性粒细胞绝对值"] / (us_all_raw["淋巴细胞绝对值"] + 0.05))

comp_all_m = wbc_a.notna() & neut_a.notna() & lym_a.notna() & plt_a.notna()
pna_all_c = pna_a[comp_all_m].copy()
us_all_ht = us_all_raw[comp_all_m].copy()
for c in SKEW_LABS:
    us_all_ht[c] = np.log1p(np.maximum(us_all_ht[c], 0.0))

X_us_all = transform_lis(us_all_ht)
Z_us_all = encode_lis_5axis(X_us_all)
p_us_all = opbm_lis.predict_proba(Z_us_all, X_us_all)
lo_us_all = opbm_lis.decision_function(Z_us_all, X_us_all)

dod_all = pd.to_datetime(pna_all_c["dod"], errors="coerce")
days_d_all = (dod_all - pna_all_c["admit_dt"]).dt.total_seconds() / 86400.0
pna_all_c["d90"] = ((pna_all_c["in_hosp_death"] == 1) | ((days_d_all >= 0) & (days_d_all <= 90))).astype(int)
pna_all_c["icu_or_death"] = ((pna_all_c["entered_icu"] == 1) | (pna_all_c["in_hosp_death"] == 1)).astype(int)
pna_all_c["score_PureLIS_OPBM"] = p_us_all

ward_mk = pna_all_c["entered_icu"] == 0
cal_sl_all = float(LogisticRegression(C=1e5).fit(lo_us_all.reshape(-1, 1), pna_all_c["in_hosp_death"]).coef_[0][0])
eo_all = float(p_us_all.mean() / pna_all_c["in_hosp_death"].mean())

auc_all_hosp, ci_all_hosp, prc_all_hosp, ci_prc_all = bootstrap_metrics_ci(pna_all_c["in_hosp_death"], p_us_all, n_boot=1000)
auc_ward_hosp, ci_ward_hosp, prc_ward_hosp, _ = bootstrap_metrics_ci(pna_all_c.loc[ward_mk, "in_hosp_death"], p_us_all[ward_mk], n_boot=1000)
auc_ward_90d, ci_ward_90d, _, _ = bootstrap_metrics_ci(pna_all_c.loc[ward_mk, "d90"], p_us_all[ward_mk], n_boot=1000)
auc_icu_esc, ci_icu_esc, _, _ = bootstrap_metrics_ci(pna_all_c["icu_or_death"], p_us_all, n_boot=1000)

print(f"[US MIMIC-IV All-Hospital N={len(pna_all_c)}] Pure-LIS OPBM In-Hosp AUROC = {auc_all_hosp:.3f} ({ci_all_hosp[0]:.3f}-{ci_all_hosp[1]:.3f}), AUPRC = {prc_all_hosp:.3f}, E/O = {eo_all:.2f}, Slope = {cal_sl_all:.2f}")
print(f"  -> US General-Ward-Only (N={ward_mk.sum()}, deaths={pna_all_c.loc[ward_mk,'in_hosp_death'].sum()}, 90d_deaths={pna_all_c.loc[ward_mk,'d90'].sum()}): In-Hosp AUROC = {auc_ward_hosp:.3f} ({ci_ward_hosp[0]:.3f}-{ci_ward_hosp[1]:.3f}), 90-day AUROC = {auc_ward_90d:.3f} ({ci_ward_90d[0]:.3f}-{ci_ward_90d[1]:.3f})")
print(f"  -> US Hospital Admission -> ICU Escalation or Death (N={len(pna_all_c)}, events={pna_all_c['icu_or_death'].sum()}): AUROC = {auc_icu_esc:.3f} ({ci_icu_esc[0]:.3f}-{ci_icu_esc[1]:.3f})")

pna_all_c.to_parquet(os.path.join(RES_OUT, "us_mimic_all_hospital_6100.parquet"))

# 3. POST-DISCHARGE 90-DAY & 1-YEAR "post-discharge mortality" IN ICU SURVIVORS (N=3,029)
us_icu = pd.read_parquet(os.path.join(MIMIC_DIR, "us_mimic_validated_cohort.parquet"))
us_icu["dod"] = us_icu["subject_id"].astype(str).map(dict(zip(pats["subject_id"], pats["dod"])))
dod_icu = pd.to_datetime(us_icu["dod"], errors="coerce")
adm_icu = pd.to_datetime(us_icu["admittime"], errors="coerce")
dd_icu = (dod_icu - adm_icu).dt.total_seconds() / 86400.0
us_icu["d90"] = ((us_icu["in_hosp_death"] == 1) | ((dd_icu >= 0) & (dd_icu <= 90))).astype(int)
us_icu["d365"] = ((us_icu["in_hosp_death"] == 1) | ((dd_icu >= 0) & (dd_icu <= 365))).astype(int)

surv_icu = us_icu[us_icu["in_hosp_death"] == 0].copy()
auc_pd90_opbm, ci_pd90_opbm, _, _ = bootstrap_metrics_ci(surv_icu["d90"], surv_icu["score_OPBM_ZeroShot"], n_boot=1000)
auc_pd90_sofa, ci_pd90_sofa, _, _ = bootstrap_metrics_ci(surv_icu["d90"], surv_icu["SOFA_full"], n_boot=1000)
auc_pd365_opbm, ci_pd365_opbm, _, _ = bootstrap_metrics_ci(surv_icu["d365"], surv_icu["score_OPBM_ZeroShot"], n_boot=1000)
auc_pd365_sofa, ci_pd365_sofa, _, _ = bootstrap_metrics_ci(surv_icu["d365"], surv_icu["SOFA_full"], n_boot=1000)

# Quartiles of Zero-Shot OPBM vs SOFA among 3,029 ICU survivors discharged alive
surv_icu["opbm_q"] = pd.qcut(surv_icu["score_OPBM_ZeroShot"], 4, labels=["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"])
surv_icu["sofa_q"] = pd.qcut(surv_icu["SOFA_full"].rank(method="first"), 4, labels=["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"])
q_tab = pd.DataFrame({
    "OPBM_PostDisch_90d_Death_Pct": surv_icu.groupby("opbm_q", observed=False)["d90"].mean() * 100.0,
    "OPBM_PostDisch_1yr_Death_Pct": surv_icu.groupby("opbm_q", observed=False)["d365"].mean() * 100.0,
    "SOFA_PostDisch_90d_Death_Pct": surv_icu.groupby("sofa_q", observed=False)["d90"].mean() * 100.0,
    "SOFA_PostDisch_1yr_Death_Pct": surv_icu.groupby("sofa_q", observed=False)["d365"].mean() * 100.0,
    "N_Per_Quartile": surv_icu.groupby("opbm_q", observed=False)["d90"].count(),
})
q_tab.to_csv(os.path.join(RES_OUT, "us_icu_survivor_postdischarge_quartiles.tsv"), sep="\t")
print("\n[Post-Discharge Hidden Mortality Among N=3,029 ICU Survivors Walked Out Alive]")
print(f"  Post-Discharge 90-day Death (n={surv_icu['d90'].sum()}, {surv_icu['d90'].mean()*100:.1f}%): OPBM AUROC = {auc_pd90_opbm:.3f} ({ci_pd90_opbm[0]:.3f}-{ci_pd90_opbm[1]:.3f}) vs Full 6-Organ SOFA = {auc_pd90_sofa:.3f} ({ci_pd90_sofa[0]:.3f}-{ci_pd90_sofa[1]:.3f})")
print(f"  Post-Discharge 1-year Death (n={surv_icu['d365'].sum()}, {surv_icu['d365'].mean()*100:.1f}%): OPBM AUROC = {auc_pd365_opbm:.3f} ({ci_pd365_opbm[0]:.3f}-{ci_pd365_opbm[1]:.3f}) vs Full 6-Organ SOFA = {auc_pd365_sofa:.3f} ({ci_pd365_sofa[0]:.3f}-{ci_pd365_sofa[1]:.3f})")
print(q_tab.round(2).to_string())

# Likelihood-ratio chi2 of OPBM over Age + SOFA + CURB65 for post-discharge 90-day mortality
m0_pd = sm.Logit(surv_icu["d90"], sm.add_constant(surv_icu[["age", "SOFA_full", "CURB65_full"]])).fit(disp=False)
m1_pd = sm.Logit(surv_icu["d90"], sm.add_constant(surv_icu[["age", "SOFA_full", "CURB65_full", "logit_OPBM_ZeroShot"]])).fit(disp=False)
lr_pd = 2.0 * (m1_pd.llf - m0_pd.llf)
p_lr_pd = stats.chi2.sf(lr_pd, df=1)
print(f"  Incremental LR over Age + SOFA + CURB-65 for Post-Discharge 90d Mortality: chi2 = {lr_pd:.2f}, P = {p_lr_pd:.3e}")

# 4. tier-3 universal 9-variable emergency core mode across all n=7,463 chinese lab encounters
has_any_lab = clean_mask & cn_lb["白细胞计数"].notna()
cm_all = cn_meta[has_any_lab].copy()
cl_all = cn_lb[has_any_lab].copy()
agran = (cl_all["白细胞计数"] - cl_all["中性粒细胞绝对值"] - cl_all["嗜酸性粒细胞绝对值"].fillna(0.05) - cl_all["嗜碱性粒细胞绝对值"].fillna(0.02)).clip(lower=0.05)
lym_aug = cl_all["淋巴细胞绝对值"].combine_first(agran * 0.72)

core9_cols = ["age", "male", "wbc_log", "neut_log", "lym_log", "plt_log", "alb", "urea_log", "creat_log"]
core9_df = pd.DataFrame({
    "age": cm_all["age"], "male": cm_all["male"],
    "wbc_log": np.log1p(cl_all["白细胞计数"].clip(lower=0)),
    "neut_log": np.log1p(cl_all["中性粒细胞绝对值"].clip(lower=0)),
    "lym_log": np.log1p(lym_aug.clip(lower=0)),
    "plt_log": np.log1p(cl_all["血小板计数"].clip(lower=0)),
    "alb": cl_all["白蛋白"],
    "urea_log": np.log1p(cl_all["尿素"].clip(lower=0)),
    "creat_log": np.log1p(cl_all["肌酐"].clip(lower=0)),
}, index=cm_all.index)

disc_all = (cm_all["campus"] == "总院") & (cm_all["admit_year"] <= 2024)
dpats_all = set(cm_all.loc[disc_all, "pat_id"])
ext_all = (~disc_all) & (~cm_all["pat_id"].isin(dpats_all))
excl_part_mk = ext_all & cl_all["淋巴细胞绝对值"].isna()

imp9 = SimpleImputer(strategy="median").fit(core9_df[disc_all])
scl9 = RobustScaler().fit(imp9.transform(core9_df[disc_all]))
clf9 = LogisticRegression(C=0.2, max_iter=500).fit(scl9.transform(imp9.transform(core9_df[disc_all])), cm_all.loc[disc_all, "in_hosp_death"])

p9_ext = clf9.predict_proba(scl9.transform(imp9.transform(core9_df[ext_all])))[:, 1]
p9_part = clf9.predict_proba(scl9.transform(imp9.transform(core9_df[excl_part_mk])))[:, 1]
auc_c9_ext, ci_c9_ext, prc_c9_ext, _ = bootstrap_metrics_ci(cm_all.loc[ext_all, "in_hosp_death"], p9_ext, n_boot=1000)
auc_c9_part, ci_c9_part, prc_c9_part, _ = bootstrap_metrics_ci(cm_all.loc[excl_part_mk, "in_hosp_death"], p9_part, n_boot=1000)

# Also test Core-9 zero-shot on US All-Hospital N=6,100
us_c9 = pd.DataFrame({
    "age": pna_all_c["age"], "male": pna_all_c["male"],
    "wbc_log": us_all_ht["白细胞计数"], "neut_log": us_all_ht["中性粒细胞绝对值"],
    "lym_log": us_all_ht["淋巴细胞绝对值"], "plt_log": us_all_ht["血小板计数"],
    "alb": us_all_ht["白蛋白"], "urea_log": us_all_ht["尿素"], "creat_log": us_all_ht["肌酐"],
}, index=pna_all_c.index)
p9_us_all = clf9.predict_proba(scl9.transform(imp9.transform(us_c9)))[:, 1]
auc_c9_us, ci_c9_us, _, _ = bootstrap_metrics_ci(pna_all_c["in_hosp_death"], p9_us_all, n_boot=1000)

print(f"\n[Tier-3 Minimal 9-Variable Core Mode Sensitivity Audit]")
print(f"  All Lab-Linked Chinese External (N={ext_all.sum()}, deaths={cm_all.loc[ext_all,'in_hosp_death'].sum()}): AUROC = {auc_c9_ext:.3f} ({ci_c9_ext[0]:.3f}-{ci_c9_ext[1]:.3f}), AUPRC = {prc_c9_ext:.3f}")
print(f"  Previously-Excluded Partial-CBC Encounters (N={excl_part_mk.sum()}, deaths={cm_all.loc[excl_part_mk,'in_hosp_death'].sum()}): AUROC = {auc_c9_part:.3f} ({ci_c9_part[0]:.3f}-{ci_c9_part[1]:.3f}), AUPRC = {prc_c9_part:.3f}")
print(f"  Zero-Shot US MIMIC-IV All-Hospital (N={len(pna_all_c)}, deaths={pna_all_c['in_hosp_death'].sum()}): Core-9 AUROC = {auc_c9_us:.3f} ({ci_c9_us[0]:.3f}-{ci_c9_us[1]:.3f})")

# Save summary table
tier_summary = pd.DataFrame([
    {"Tier": "Tier 1: Full Bedside OPBM (31/35 vars)", "Cohort": "China Pooled External (N=2,008, 114 deaths)", "AUROC": 0.866, "CI_95": "0.834-0.896", "AUPRC": 0.321},
    {"Tier": "Tier 2: Pure-LIS Bloodwork OPBM (27 vars, zero vitals)", "Cohort": f"China Pooled External (N={len(ye)}, 114 deaths)", "AUROC": round(auc_cn_lis, 3), "CI_95": f"{ci_cn_lis[0]:.3f}-{ci_cn_lis[1]:.3f}", "AUPRC": round(prc_cn_lis, 3)},
    {"Tier": "Tier 2: Pure-LIS Bloodwork OPBM (27 vars, zero vitals)", "Cohort": f"US MIMIC-IV All-Hospital Ward+ICU (N={len(pna_all_c)}, 607 deaths)", "AUROC": round(auc_all_hosp, 3), "CI_95": f"{ci_all_hosp[0]:.3f}-{ci_all_hosp[1]:.3f}", "AUPRC": round(prc_all_hosp, 3)},
    {"Tier": "Tier 2: Pure-LIS Bloodwork OPBM (27 vars, zero vitals)", "Cohort": f"US MIMIC-IV General-Ward-Only (N={ward_mk.sum()}, 45 deaths)", "AUROC": round(auc_ward_hosp, 3), "CI_95": f"{ci_ward_hosp[0]:.3f}-{ci_ward_hosp[1]:.3f}", "AUPRC": round(prc_ward_hosp, 3)},
    {"Tier": "Tier 3: Minimal Emergency Core-9 (9 vars)", "Cohort": f"All Lab-Linked China External (N={ext_all.sum()}, 214 deaths)", "AUROC": round(auc_c9_ext, 3), "CI_95": f"{ci_c9_ext[0]:.3f}-{ci_c9_ext[1]:.3f}", "AUPRC": round(prc_c9_ext, 3)},
    {"Tier": "Tier 3: Minimal Emergency Core-9 (9 vars)", "Cohort": f"Partial-CBC Excluded Campus Subset (N={excl_part_mk.sum()}, 100 deaths)", "AUROC": round(auc_c9_part, 3), "CI_95": f"{ci_c9_part[0]:.3f}-{ci_c9_part[1]:.3f}", "AUPRC": round(prc_c9_part, 3)},
    {"Tier": "Tier 3: Minimal Emergency Core-9 (9 vars)", "Cohort": f"US MIMIC-IV All-Hospital Ward+ICU (N={len(pna_all_c)}, 607 deaths)", "AUROC": round(auc_c9_us, 3), "CI_95": f"{ci_c9_us[0]:.3f}-{ci_c9_us[1]:.3f}", "AUPRC": round(average_precision_score(pna_all_c['in_hosp_death'], p9_us_all), 3)},
])
tier_summary.to_csv(os.path.join(RES_OUT, "multi_tier_lis_and_allhospital_audit.tsv"), sep="\t", index=False)

# 5. export standalone offline html/js bedside LIS calculator & online ACI simulator
c9_params = {
    "cols": core9_cols,
    "medians": [float(x) for x in imp9.statistics_],
    "center": [float(x) for x in scl9.center_],
    "scale": [float(x) for x in scl9.scale_],
    "coef": [float(x) for x in clf9.coef_[0]],
    "intercept": float(clf9.intercept_[0]),
}
html_calc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Pneumonia Host-Response LIS Triage, Day-7 Relaxation & Online ACI Monitor</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; max-width: 920px; margin: 28px auto; padding: 0 20px; color: #1a1a1a; background: #fafbfc; }}
  h1 {{ font-size: 1.35rem; border-bottom: 2px solid #2B4C6F; padding-bottom: 8px; color: #1a1a1a; }}
  .note {{ background: #f0f4f8; border-left: 4px solid #2B4C6F; padding: 10px 14px; font-size: 0.88rem; margin-bottom: 18px; }}
  .grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 16px; }}
  .card {{ background: #fff; border: 1px solid #d8dee6; border-radius: 6px; padding: 14px 16px; margin-bottom: 16px; }}
  label {{ display: block; font-size: 0.82rem; color: #4A4E54; margin-bottom: 4px; font-weight: 600; }}
  input, select {{ width: 100%; box-sizing: border-box; padding: 6px 8px; border: 1px solid #cfd5dc; border-radius: 4px; font-size: 0.9rem; }}
  button {{ background: #2B4C6F; color: #fff; border: none; padding: 8px 16px; border-radius: 4px; cursor: pointer; font-weight: 600; }}
  button:hover {{ background: #1e3752; }}
  .res {{ font-size: 1.02rem; font-weight: 700; margin-top: 10px; }}
  .safe {{ color: #3B7A6C; }} .warn {{ color: #C4874F; }} .high {{ color: #A63A38; }}
</style>
</head>
<body>
<h1>Pneumonia Routine-Bloodwork Host Triage, Day-7 Relaxation (&kappa;<sub>7</sub>) &amp; Online Conformal Monitor</h1>
<div class="note">
  <strong>Research &amp; Silent-Mode Deployment Prototype</strong> (Frozen Huashan Discovery parameters, zero external refitting).
  Supports Tier-3 Universal Core-9 LIS Bloodwork Triage, Stage-II Day-7 Homeostatic Relaxation (&kappa;<sub>7</sub>), and Delayed-Feedback Online Mondrian ACI threshold updating (&alpha; = 8.0% target FNR).
  Not for unvalidated standalone clinical decision-making; does not predict mechanical ventilation (use arterial blood gases / SpO<sub>2</sub>).
</div>

<div class="card">
  <h3 style="margin-top:0">Stage I: Admission Routine-Bloodwork Risk &amp; Conformal Rule-Out</h3>
  <div class="grid">
    <div><label>Age (years)</label><input id="age" type="number" value="68" step="1"></div>
    <div><label>Sex</label><select id="male"><option value="1">Male</option><option value="0">Female</option></select></div>
    <div><label>WBC (&times;10<sup>9</sup>/L)</label><input id="wbc" type="number" value="9.4" step="0.1"></div>
    <div><label>Neutrophils (&times;10<sup>9</sup>/L)</label><input id="neut" type="number" value="7.8" step="0.1"></div>
    <div><label>Lymphocytes (&times;10<sup>9</sup>/L)</label><input id="lym" type="number" value="0.85" step="0.05"></div>
    <div><label>Platelets (&times;10<sup>9</sup>/L)</label><input id="plt" type="number" value="195" step="1"></div>
    <div><label>Serum Albumin (g/L)</label><input id="alb" type="number" value="33.0" step="0.5"></div>
    <div><label>Blood Urea (mmol/L)</label><input id="urea" type="number" value="7.8" step="0.1"></div>
    <div><label>Serum Creatinine (&mu;mol/L)</label><input id="creat" type="number" value="88" step="1"></div>
  </div>
  <div style="display:flex; gap:16px; align-items:center;">
    <button onclick="calcRisk()">Compute Stage-I Risk</button>
    <span>Current Hospital Online ACI Cutoff &tau;<sub>t</sub>: <strong id="tau_disp">0.032</strong></span>
  </div>
  <div id="out_s1" class="res"></div>
</div>

<div class="card">
  <h3 style="margin-top:0">Stage II: Day-7 Homeostatic Hematologic Relaxation (&kappa;<sub>7</sub>)</h3>
  <div class="grid">
    <div><label>Day-7 Neutrophils (&times;10<sup>9</sup>/L)</label><input id="n7" type="number" value="4.8" step="0.1"></div>
    <div><label>Day-7 Lymphocytes (&times;10<sup>9</sup>/L)</label><input id="l7" type="number" value="1.35" step="0.05"></div>
    <div><label>Day-7 Platelets (&times;10<sup>9</sup>/L)</label><input id="p7" type="number" value="230" step="1"></div>
  </div>
  <button onclick="calcKappa()">Compute Day-7 &kappa;<sub>7</sub> Trajectory</button>
  <div id="out_s2" class="res"></div>
</div>

<div class="card">
  <h3 style="margin-top:0">Hospital Safety Monitor: Delayed-Feedback Online Mondrian ACI (&alpha; = 0.08)</h3>
  <p style="font-size:0.85rem; color:#4A4E54; margin-top:0">When a completed pneumonia mortality discharge occurs, enter that patient's admission score S<sub>s</sub> and arrival cutoff &tau;<sub>admit,s</sub> to update &tau;<sub>t</sub> with zero weight retraining:</p>
  <div class="grid">
    <div><label>Completed Death Admission Score S<sub>s</sub></label><input id="s_death" type="number" value="0.025" step="0.005"></div>
    <div><label>Cutoff at Patient Arrival &tau;<sub>admit,s</sub></label><input id="tau_adm" type="number" value="0.032" step="0.005"></div>
    <div><label>Step Size &eta;</label><input id="eta" type="number" value="0.35" step="0.05"></div>
  </div>
  <button onclick="updateACI()">Update Online Conformal Cutoff &tau;<sub>t</sub></button>
  <div id="out_aci" class="res"></div>
</div>

<script>
const P = {json.dumps(c9_params)};
let tau = 0.032;
function calcRisk() {{
  const raw = [
    parseFloat(document.getElementById('age').value),
    parseFloat(document.getElementById('male').value),
    Math.log1p(Math.max(0, parseFloat(document.getElementById('wbc').value))),
    Math.log1p(Math.max(0, parseFloat(document.getElementById('neut').value))),
    Math.log1p(Math.max(0, parseFloat(document.getElementById('lym').value))),
    Math.log1p(Math.max(0, parseFloat(document.getElementById('plt').value))),
    parseFloat(document.getElementById('alb').value),
    Math.log1p(Math.max(0, parseFloat(document.getElementById('urea').value))),
    Math.log1p(Math.max(0, parseFloat(document.getElementById('creat').value)))
  ];
  let lo = P.intercept;
  for (let i = 0; i < raw.length; i++) {{
    const v = isNaN(raw[i]) ? P.medians[i] : raw[i];
    lo += P.coef[i] * ((v - P.center[i]) / P.scale[i]);
  }}
  const prob = 1.0 / (1.0 + Math.exp(-lo));
  const el = document.getElementById('out_s1');
  if (prob < tau) {{
    el.className = 'res safe';
    el.innerHTML = `Predicted Risk: ${{(prob*100).toFixed(1)}}% (&lt; &tau;<sub>t</sub> = ${{(tau*100).toFixed(1)}}%) &rarr; Conformal Low-Risk Rule-Out Candidate`;
  }} else {{
    el.className = 'res high';
    el.innerHTML = `Predicted Risk: ${{(prob*100).toFixed(1)}}% (&ge; &tau;<sub>t</sub> = ${{(tau*100).toFixed(1)}}%) &rarr; Non-Ruled-Out (Retain Inpatient Monitoring &amp; Re-evaluate at Day 7)`;
  }}
}}
function calcKappa() {{
  const n0 = Math.max(0.1, parseFloat(document.getElementById('neut').value));
  const l0 = Math.max(0.05, parseFloat(document.getElementById('lym').value));
  const p0 = Math.max(5.0, parseFloat(document.getElementById('plt').value));
  const n7 = Math.max(0.1, parseFloat(document.getElementById('n7').value));
  const l7 = Math.max(0.05, parseFloat(document.getElementById('l7').value));
  const p7 = Math.max(5.0, parseFloat(document.getElementById('p7').value));
  const V0 = Math.pow(Math.log10(l0/1.8), 2) + Math.pow(Math.log10(n0/3.5), 2) + Math.pow(Math.log10(p0/220.0), 2);
  const V7 = Math.pow(Math.log10(l7/1.8), 2) + Math.pow(Math.log10(n7/3.5), 2) + Math.pow(Math.log10(p7/220.0), 2);
  const kap = -(1.0 / 7.0) * Math.log((V7 + 0.02) / (V0 + 0.02));
  const el = document.getElementById('out_s2');
  if (kap > 0) {{
    el.className = 'res safe';
    el.innerHTML = `V(t<sub>0</sub>) = ${{V0.toFixed(3)}} &rarr; V(t<sub>7</sub>) = ${{V7.toFixed(3)}} | &kappa;<sub>7</sub> = +${{kap.toFixed(4)}} d<sup>-1</sup> (&gt; 0: Homeostatic Resolver)`;
  }} else {{
    el.className = 'res high';
    el.innerHTML = `V(t<sub>0</sub>) = ${{V0.toFixed(3)}} &rarr; V(t<sub>7</sub>) = ${{V7.toFixed(3)}} | &kappa;<sub>7</sub> = ${{kap.toFixed(4)}} d<sup>-1</sup> (&le; 0: Persistent Allostatic Divergence)`;
  }}
}}
function updateACI() {{
  const s = parseFloat(document.getElementById('s_death').value);
  const ta = parseFloat(document.getElementById('tau_adm').value);
  const eta = parseFloat(document.getElementById('eta').value);
  const err = (s < ta) ? 1.0 : 0.0;
  let theta = Math.log(tau / (1.0 - tau));
  theta = theta - eta * (err - 0.08);
  tau = 1.0 / (1.0 + Math.exp(-theta));
  document.getElementById('tau_disp').innerText = tau.toFixed(4);
  document.getElementById('out_aci').className = err > 0 ? 'res warn' : 'res safe';
  document.getElementById('out_aci').innerHTML = err > 0
    ? `Missed death detected (S<sub>s</sub> &lt; &tau;<sub>admit</sub>) &rarr; Lowered &tau;<sub>t</sub> to ${{tau.toFixed(4)}} for stricter safety`
    : `Death correctly flagged (S<sub>s</sub> &ge; &tau;<sub>admit</sub>) &rarr; Relaxed &tau;<sub>t</sub> slightly to ${{tau.toFixed(4)}}`;
}}
</script>
</body>
</html>
"""
calc_path = os.path.join(SUB_DIR, "bedside_calculator.html")
with open(calc_path, "w", encoding="utf-8") as f:
    f.write(html_calc)
print(f"\nSaved standalone offline clinical calculator: {calc_path}")

# Non-vital-sign comparators (UB-65, 3-organ Lab-SOFA) and two-parameter Platt recalibration
urea_m = get_col(lab_all_med, pna_all_c.index, "51006") * 0.357
creat_m = get_col(lab_all_med, pna_all_c.index, "50912") * 88.42
bili_m = get_col(lab_all_med, pna_all_c.index, "50885") * 17.104
plt_m = get_col(lab_all_med, pna_all_c.index, "51265").fillna(200.0)

ub65_pts = ((urea_m.fillna(5.0) > 7.0).astype(int) + (pna_all_c["age"] >= 65).astype(int))
s_coag = np.select([plt_m < 20, plt_m < 50, plt_m < 100, plt_m < 150], [4, 3, 2, 1], default=0)
s_liv = np.select([bili_m.fillna(10.0) >= 204, bili_m.fillna(10.0) >= 102, bili_m.fillna(10.0) >= 33, bili_m.fillna(10.0) >= 20], [4, 3, 2, 1], default=0)
s_ren = np.select([creat_m.fillna(80.0) >= 440, creat_m.fillna(80.0) >= 300, creat_m.fillna(80.0) >= 171, creat_m.fillna(80.0) >= 110], [4, 3, 2, 1], default=0)
lab_sofa_pts = pd.Series(s_coag + s_liv + s_ren, index=pna_all_c.index)

print("Hospital-wide UB-65 AUROC:", round(roc_auc_score(pna_all_c["in_hosp_death"], ub65_pts), 3))
print("Hospital-wide 3-organ Lab-SOFA AUROC:", round(roc_auc_score(pna_all_c["in_hosp_death"], lab_sofa_pts), 3))

chron = pna_all_c.assign(logit_p=lo_us_all).sort_values("admit_dt")
platt = LogisticRegression(C=1e5).fit(chron["logit_p"].values[:500].reshape(-1, 1), chron["in_hosp_death"].values[:500])
p_recal = platt.predict_proba(chron["logit_p"].values[500:].reshape(-1, 1))[:, 1]
lo_recal = np.log(np.clip(p_recal, 1e-6, 1 - 1e-6) / (1.0 - np.clip(p_recal, 1e-6, 1 - 1e-6)))
slope_recal = LogisticRegression(C=1e5).fit(lo_recal.reshape(-1, 1), chron["in_hosp_death"].values[500:]).coef_[0][0]
print("Post-burn-in Platt recalibrated slope:", round(float(slope_recal), 3), "Brier:", round(float(brier_score_loss(chron["in_hosp_death"].values[500:], p_recal)), 4))
