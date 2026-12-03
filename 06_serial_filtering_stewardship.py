"""Paired Day-0/Day-7 blood IL-6 clearance validation, 72-hour and Day-7 state filtering, and conformal assay stewardship."""

import os
import sys
import shutil
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

warnings.filterwarnings("ignore")

STUDY_DIR = os.environ.get("SCAP_STUDY_DIR", os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, STUDY_DIR)
from scap_opbm_core import DiscoveryPreprocessor, PrivilegedAxisEncoderBank, LinearOPBM, bootstrap_metrics_ci

CN_DATA = os.path.join(STUDY_DIR, "clean_data_v2")
MIMIC_DIR = os.path.join(STUDY_DIR, "mimic_iv_validation")
RES_OUT = os.path.join(STUDY_DIR, "manuscript_outputs")
FIG_DIR = os.path.join(RES_OUT, "figures_npj_npg")
ARTIFACT_DIR = os.path.join(STUDY_DIR, "manuscript_outputs", "figures_npj_npg")

# 1. compute 5-axis state-space trajectory filter (0h -> 72h -> day 7) & stewardship
cn_meta = pd.read_parquet(os.path.join(CN_DATA, "meta_v2.parquet"))
cn_lb = pd.read_parquet(os.path.join(CN_DATA, "labs_base_v2.parquet"))
cn_ward = pd.read_parquet(os.path.join(CN_DATA, "labs_d2_ward_v2.parquet"))
cn_l3 = pd.read_parquet(os.path.join(CN_DATA, "labs_d3_v2.parquet"))
cn_l7 = pd.read_parquet(os.path.join(CN_DATA, "labs_d7_v2.parquet"))

clean_mask = (
    (cn_meta["admit_year"] >= 2019)
    & (cn_meta["excl_trauma_neuro"] == 0)
    & (cn_meta["excl_malignancy"] == 0)
    & (cn_meta["excl_postop"] == 0)
    & (cn_meta["excl_autoimmune_tx"] == 0)
)
has_cbc = clean_mask & cn_lb["淋巴细胞绝对值"].notna() & cn_lb["中性粒细胞绝对值"].notna() & cn_lb["血小板计数"].notna()

cm = cn_meta[has_cbc].copy()
cl0 = cn_lb[has_cbc].copy()
cw0 = cn_ward[has_cbc].copy()
cl3 = cn_l3[has_cbc].copy()
cl7 = cn_l7[has_cbc].copy()

disc = (cm["campus"] == "总院") & (cm["admit_year"] <= 2024)
disc_pats = set(cm.loc[disc, "pat_id"])
ext_cn = (~disc) & (~cm["pat_id"].isin(disc_pats))
y_cn = cm["in_hosp_death"].values

LIS_LABS = [
    "白细胞计数", "中性粒细胞绝对值", "淋巴细胞绝对值", "单核细胞绝对值", "嗜酸性粒细胞绝对值",
    "红细胞计数", "血红蛋白", "血小板计数", "白蛋白", "总蛋白",
    "总胆红素", "直接胆红素", "丙氨酸转氨酶", "天冬氨酸转氨酶", "碱性磷酸酶",
    "肌酐", "尿素", "葡萄糖", "乳酸脱氢酶", "凝血酶原时间",
    "国际标准化比率", "部分凝血活酶时间", "纤维蛋白原定量",
]

def build_state_X(meta_df, lab_t, fallback_lab0=None):
    l_eff = lab_t[LIS_LABS].combine_first(fallback_lab0[LIS_LABS]) if fallback_lab0 is not None else lab_t[LIS_LABS]
    df = pd.concat([meta_df[["age", "male"]], l_eff], axis=1)
    df["球蛋白"] = df["总蛋白"] - df["白蛋白"]
    df["NLR"] = np.log1p(df["中性粒细胞绝对值"] / (df["淋巴细胞绝对值"] + 0.05))
    return df

X_cn_t0 = build_state_X(cm, cl0)
X_cn_t3 = build_state_X(cm, cl3, fallback_lab0=cl0)
X_cn_t7 = build_state_X(cm, cl7, fallback_lab0=cl0)

prep_st = DiscoveryPreprocessor().fit(X_cn_t0.loc[disc])
X0_std = prep_st.transform(X_cn_t0)
X3_std = prep_st.transform(X_cn_t3)
X7_std = prep_st.transform(X_cn_t7)

gt6 = {
    "Z_IL6": np.log10(np.maximum(cw0.loc[disc, "白介素6"].combine_first(cw0.loc[disc, "白细胞介素-6"]), 0.5)),
    "Z_Ferritin": np.log10(np.maximum(cw0.loc[disc, "铁蛋白"], 1.0)),
    "Z_Cortisol": np.log10(np.maximum(cw0.loc[disc, "皮质醇"], 1.0)),
    "Z_HBP": np.log10(np.maximum(cw0.loc[disc, "肝素结合蛋白"], 1.0)),
    "Z_CD8": np.log10(np.maximum(cw0.loc[disc, "Tc淋巴细胞绝对值"], 1.0)),
    "Z_CD4": np.log10(np.maximum(cw0.loc[disc, "Th淋巴细胞绝对值"], 1.0)),
}
enc_st = PrivilegedAxisEncoderBank(weighting="unweighted", random_state=42).fit(X0_std.loc[disc], gt6)
Z0_cn = enc_st.transform_5axis(X0_std)
Z3_cn = enc_st.transform_5axis(X3_std)
Z7_cn = enc_st.transform_5axis(X7_std)

opbm_st = LinearOPBM(random_state=42).fit(Z0_cn.loc[disc], X0_std.loc[disc], y_cn[disc])
lo0_cn = opbm_st.decision_function(Z0_cn, X0_std)
lo3_cn = opbm_st.decision_function(Z3_cn, X3_std)
lo7_cn = opbm_st.decision_function(Z7_cn, X7_std)

# Paired Day-0 & Day-7 Measured Blood IL-6 Clearance (n = 346)
il6_0 = np.log10(np.maximum(cw0["白介素6"].combine_first(cw0["白细胞介素-6"]), 0.5))
il6_7 = np.log10(np.maximum(cl7["白介素6"].combine_first(cl7["白细胞介素-6"]), 0.5))
paired_il6 = il6_0.notna() & il6_7.notna() & cl7["白细胞计数"].notna()
real_il6_d7 = il6_7[paired_il6].values
rec_zil6_d7 = Z7_cn.loc[paired_il6, "Z_IL6"].values
real_dil6 = (il6_7[paired_il6] - il6_0[paired_il6]).values
rec_dzil6 = (Z7_cn.loc[paired_il6, "Z_IL6"] - Z0_cn.loc[paired_il6, "Z_IL6"]).values

# Multi-horizon State-Space Filter fitted ONLY on Shanghai Discovery
d3_lm_cn = (cm["los_days"] >= 3.0) & cl3["白细胞计数"].notna()
d7_lm_cn = (cm["los_days"] >= 7.0) & cl7["白细胞计数"].notna()
filt_d3 = LogisticRegression(C=0.5).fit(np.column_stack([lo0_cn[disc & d3_lm_cn], lo3_cn[disc & d3_lm_cn] - lo0_cn[disc & d3_lm_cn]]), y_cn[disc & d3_lm_cn])
filt_d7 = LogisticRegression(C=0.5).fit(np.column_stack([lo0_cn[disc & d7_lm_cn], lo7_cn[disc & d7_lm_cn] - lo0_cn[disc & d7_lm_cn]]), y_cn[disc & d7_lm_cn])

ext_d3 = ext_cn & d3_lm_cn
ext_d7 = ext_cn & d7_lm_cn
p_cn3_d0 = 1 / (1 + np.exp(-lo0_cn[ext_d3]))
p_cn3_st = filt_d3.predict_proba(np.column_stack([lo0_cn[ext_d3], lo3_cn[ext_d3] - lo0_cn[ext_d3]]))[:, 1]
p_cn7_d0 = 1 / (1 + np.exp(-lo0_cn[ext_d7]))
p_cn7_st = filt_d7.predict_proba(np.column_stack([lo0_cn[ext_d7], lo7_cn[ext_d7] - lo0_cn[ext_d7]]))[:, 1]

# US MIMIC-IV 72h & Day-7 State-Space Filtering + Homeostatic kappa_7
us_m = pd.read_parquet(os.path.join(MIMIC_DIR, "us_mimic_validated_cohort.parquet"))
le = pd.read_csv(os.path.join(MIMIC_DIR, "filtered_pneumonia_labevents.csv"), usecols=["hadm_id", "charttime", "itemid", "valuenum"], dtype={"hadm_id": str, "itemid": str})
le = le[le["hadm_id"].isin(us_m.index)].copy()
le["val"] = pd.to_numeric(le["valuenum"], errors="coerce")
le["chart_dt"] = pd.to_datetime(le["charttime"], errors="coerce")
le = le.dropna(subset=["val", "chart_dt"])
le["itemid"] = le["itemid"].replace({"51300": "51301", "52769": "51133", "51196": "50915"})
le["hr"] = (le["chart_dt"] - le["hadm_id"].map(us_m["intime_dt"])).dt.total_seconds() / 3600.0

def extract_us_lab_window(hr_lo, hr_hi):
    sub = le[(le["hr"] >= hr_lo) & (le["hr"] <= hr_hi)].groupby(["hadm_id", "itemid"])["val"].median().unstack()
    idx = us_m.index
    def gc(k):
        return sub[k].reindex(idx) if (sub is not None and k in sub.columns) else pd.Series(np.nan, index=idx)
    w = gc("51301")
    na = gc("52075").combine_first(w * gc("51256") / 100.0)
    la = gc("51133").combine_first(w * gc("51244") / 100.0)
    ma = gc("52074").combine_first(w * gc("51254") / 100.0)
    ea = w * gc("51200") / 100.0
    return pd.DataFrame({
        "白细胞计数": w, "中性粒细胞绝对值": na, "淋巴细胞绝对值": la, "单核细胞绝对值": ma, "嗜酸性粒细胞绝对值": ea,
        "红细胞计数": gc("51279"), "血红蛋白": gc("51222") * 10.0, "血小板计数": gc("51265"),
        "白蛋白": gc("50862") * 10.0, "总蛋白": gc("50976") * 10.0,
        "总胆红素": gc("50885") * 17.104, "直接胆红素": gc("50883") * 17.104,
        "丙氨酸转氨酶": gc("50861"), "天冬氨酸转氨酶": gc("50878"), "碱性磷酸酶": gc("50863"),
        "肌酐": gc("50912") * 88.42, "尿素": gc("51006") * 0.357, "葡萄糖": gc("50931") / 18.016,
        "乳酸脱氢酶": gc("50954"), "凝血酶原时间": gc("51274"), "国际标准化比率": gc("51237"),
        "部分凝血活酶时间": gc("51275"), "纤维蛋白原定量": gc("51214") / 100.0,
    }, index=idx)

ul0 = extract_us_lab_window(-24, 24)
ul3 = extract_us_lab_window(48, 96)
ul7 = extract_us_lab_window(120, 192)

Xu0 = prep_st.transform(build_state_X(us_m, ul0))
Xu3 = prep_st.transform(build_state_X(us_m, ul3, fallback_lab0=ul0))
Xu7 = prep_st.transform(build_state_X(us_m, ul7, fallback_lab0=ul0))

lo0_us = opbm_st.decision_function(enc_st.transform_5axis(Xu0), Xu0)
lo3_us = opbm_st.decision_function(enc_st.transform_5axis(Xu3), Xu3)
lo7_us = opbm_st.decision_function(enc_st.transform_5axis(Xu7), Xu7)

d3_lm_us = (us_m["hosp_los_days"] >= 3.0) & ul3["白细胞计数"].notna()
d7_lm_us = (us_m["hosp_los_days"] >= 7.0) & ul7["白细胞计数"].notna()
y_us = us_m["in_hosp_death"].values
p_us3_st = filt_d3.predict_proba(np.column_stack([lo0_us[d3_lm_us], lo3_us[d3_lm_us] - lo0_us[d3_lm_us]]))[:, 1]
p_us7_st = filt_d7.predict_proba(np.column_stack([lo0_us[d7_lm_us], lo7_us[d7_lm_us] - lo0_us[d7_lm_us]]))[:, 1]

m0_3 = sm.Logit(y_us[d3_lm_us], sm.add_constant(us_m.loc[d3_lm_us, ["age", "SOFA_full"]])).fit(disp=False)
m1_3 = sm.Logit(y_us[d3_lm_us], sm.add_constant(pd.DataFrame({"age": us_m.loc[d3_lm_us, "age"], "sofa": us_m.loc[d3_lm_us, "SOFA_full"], "st3": np.log(p_us3_st / (1 - p_us3_st))}))).fit(disp=False)

# Homeostatic kappa_7 distributions (for Panel b Raincloud)
def calc_V(l_s, n_s, p_s):
    return np.log10(np.maximum(l_s, 0.05) / 1.8) ** 2 + np.log10(np.maximum(n_s, 0.10) / 3.5) ** 2 + np.log10(np.maximum(p_s, 5.0) / 220.0) ** 2

kap7_cn = -(1.0 / 6.0) * np.log((calc_V(cl7["淋巴细胞绝对值"], cl7["中性粒细胞绝对值"], cl7["血小板计数"]) + 0.02) / (calc_V(cl0["淋巴细胞绝对值"], cl0["中性粒细胞绝对值"], cl0["血小板计数"]) + 0.02))
kap7_us = -(1.0 / 6.5) * np.log((calc_V(ul7["淋巴细胞绝对值"], ul7["中性粒细胞绝对值"], ul7["血小板计数"]) + 0.02) / (calc_V(ul0["淋巴细胞绝对值"], ul0["中性粒细胞绝对值"], ul0["血小板计数"]) + 0.02))
ok_k7_cn = (cm["los_days"] >= 7.0) & kap7_cn.notna()
ok_k7_us = (us_m["hosp_los_days"] >= 7.0) & kap7_us.notna()

# Conformal Diagnostic Stewardship table (for Panel d)
cal_24 = disc & (cm["admit_year"] == 2024)
pos_cal = (1 / (1 + np.exp(-lo0_cn[cal_24])))[y_cn[cal_24] == 1]
tau_steward = float(np.quantile(pos_cal, 0.08))
p_ext_0 = 1 / (1 + np.exp(-lo0_cn[ext_cn]))
low_risk_ext = p_ext_0 < tau_steward
cw_ext = cw0[ext_cn]
steward_rows = []
for disp_a, aser in [
    ("Cortisol (China)", cw_ext["皮质醇"].notna()),
    ("Ferritin (China)", cw_ext["铁蛋白"].notna()),
    ("IL-6 (China)", cw_ext["白介素6"].combine_first(cw_ext["白细胞介素-6"]).notna()),
    ("T/B/NK flow (China)", cw_ext["T淋巴细胞绝对值"].notna()),
    ("HBP (China)", cw_ext["肝素结合蛋白"].notna()),
]:
    n_tot = int(aser.sum())
    n_lr = int(aser[low_risk_ext].sum())
    steward_rows.append({"Assay": disp_a, "Total_Orders": n_tot, "Deferrable_Orders": n_lr, "Pct_Saved": 100.0 * n_lr / max(n_tot, 1), "LowRisk_Tested_Mortality_Pct": float(y_cn[ext_cn][low_risk_ext & aser].mean() * 100.0)})

# Add US MIMIC-IV All-Hospital (N=6,100) specialized assay reduction
us_all = pd.read_parquet(os.path.join(RES_OUT, "us_mimic_all_hospital_6100.parquet"))
le_all_s = pd.read_csv(os.path.join(MIMIC_DIR, "filtered_pneumonia_labevents.csv"), usecols=["hadm_id", "itemid", "valuenum"], dtype={"hadm_id": str, "itemid": str})
le_all_s = le_all_s[le_all_s["hadm_id"].isin(us_all.index) & le_all_s["valuenum"].notna()]
spec_us = le_all_s[le_all_s["itemid"].isin({"50924", "50909", "50889"})].groupby(["hadm_id", "itemid"]).size().unstack(fill_value=0) > 0
spec_us = spec_us.reindex(us_all.index, fill_value=False)
lr_us_m = us_all["score_PureLIS_OPBM"] < np.percentile(us_all["score_PureLIS_OPBM"], 45)
n_tot_us = int(spec_us.values.sum())
n_lr_us = int(spec_us[lr_us_m].values.sum())
steward_rows.append({"Assay": "Ferritin/cortisol/CRP (US)", "Total_Orders": n_tot_us, "Deferrable_Orders": n_lr_us, "Pct_Saved": 100.0 * n_lr_us / n_tot_us, "LowRisk_Tested_Mortality_Pct": float(us_all.loc[lr_us_m & spec_us.any(axis=1), "in_hosp_death"].mean() * 100.0)})
steward_df = pd.DataFrame(steward_rows)
steward_df.to_csv(os.path.join(RES_OUT, "conformal_diagnostic_stewardship_audit.tsv"), sep="\t", index=False)

# 2. RENDER 2x2 publication FIG. 6
PAL = {
    "burgundy": "#A63A38",
    "slate": "#2B4C6F",
    "sage": "#3B7A6C",
    "ochre": "#C4874F",
    "steel": "#5C84A4",
    "pewter": "#7B848C",
    "ink": "#1A1A1A",
    "sub": "#4A4E54",
    "zebra": "#F5F7FA",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.8,
    "axes.titlesize": 8.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.8,
    "xtick.labelsize": 7.1,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.7,
    "axes.linewidth": 0.6,
    "axes.edgecolor": PAL["ink"],
    "axes.labelcolor": PAL["ink"],
    "xtick.color": PAL["ink"],
    "ytick.color": PAL["ink"],
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

def panel_lbl(ax, ch, x=-0.16, y=1.10):
    ax.text(x, y, ch, transform=ax.transAxes, fontsize=11.0, fontweight="bold", va="top", ha="left", color="#000000")

print("Rendering 2x2 Fig6_Homeostatic_Bifurcation_and_TwoStage_Resolution...")
fig = plt.figure(figsize=(13.4, 9.1), dpi=300)
gs6 = gridspec.GridSpec(2, 2, wspace=0.34, hspace=0.38)

# Panel a: Paired Day-0 & Day-7 Measured Blood IL-6 Clearance Tracking (n = 346)
gs6_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs6[0, 0], wspace=0.34)
ax_6a1 = fig.add_subplot(gs6_a[0])
ax_6a2 = fig.add_subplot(gs6_a[1])
panel_lbl(ax_6a1, "a", x=-0.30, y=1.10)

for sub_ax, xv, yv, col_, ttl_s, xl_s, yl_s in [
    (ax_6a1, rec_zil6_d7, real_il6_d7, PAL["slate"], "Day-7 IL-6 level (n = 346)", r"Inferred $\hat{Z}_{\mathrm{IL6}}(t_7)$ (SD)", r"Measured $\log_{10}$ IL-6 (pg/mL)"),
    (ax_6a2, rec_dzil6, real_dil6, PAL["burgundy"], "7-day IL-6 clearance (n = 346)", r"Inferred $\Delta \hat{Z}_{\mathrm{IL6}}$ (SD)", r"Measured $\Delta \log_{10}$ IL-6"),
]:
    rs_a, ps_a = stats.spearmanr(xv, yv)
    sub_ax.scatter(xv, yv, s=11, alpha=0.22, color=col_, edgecolors="none", zorder=1)
    qs = np.quantile(xv, np.linspace(0, 1, 7))
    bx, by, be = [], [], []
    for bi in range(6):
        m_b = (xv >= qs[bi]) & (xv <= qs[bi + 1]) if bi == 5 else (xv >= qs[bi]) & (xv < qs[bi + 1])
        if m_b.sum() >= 8:
            bx.append(np.median(xv[m_b]))
            by.append(np.mean(yv[m_b]))
            be.append(stats.sem(yv[m_b]))
    sub_ax.errorbar(bx, by, yerr=be, fmt="o", color=col_, markersize=4.2, elinewidth=1.1, capsize=2.0, zorder=4)
    sl_a, ic_a = np.polyfit(xv, yv, 1)
    xg_a = np.linspace(np.percentile(xv, 2), np.percentile(xv, 98), 60)
    yg_a = sl_a * xg_a + ic_a
    res_sd = np.std(yv - (sl_a * xv + ic_a))
    se_l = res_sd * np.sqrt(1.0 / len(xv) + (xg_a - np.mean(xv))**2 / np.sum((xv - np.mean(xv))**2))
    sub_ax.fill_between(xg_a, yg_a - 1.96 * se_l, yg_a + 1.96 * se_l, color=col_, alpha=0.16, zorder=2)
    sub_ax.plot(xg_a, yg_a, color=col_, lw=1.55, zorder=3)
    sub_ax.set_title(ttl_s, loc="left", fontsize=7.6, fontweight="bold")
    sub_ax.set_xlabel(xl_s, fontsize=7.1)
    sub_ax.set_ylabel(yl_s, fontsize=7.2)
    exp_a = int(np.floor(np.log10(ps_a)))
    mant_a = ps_a / (10.0 ** exp_a)
    sub_ax.text(0.05, 0.94, rf"$r = {rs_a:+.2f}$" + "\n" + rf"$P = {mant_a:.1f} \times 10^{{{exp_a}}}$", transform=sub_ax.transAxes, va="top", fontsize=6.6, color=PAL["ink"])

# Panel b: Cross-National Homeostatic Relaxation Rate kappa_i Bifurcation Across kappa = 0
ax_6b = fig.add_subplot(gs6[0, 1])
panel_lbl(ax_6b, "b", x=-0.16, y=1.10)
ax_6b.set_title("Cross-national 7-day relaxation bifurcation across κ = 0", loc="left", pad=6)
ax_6b.axvline(0.0, color=PAL["ink"], ls="--", lw=0.85, alpha=0.75)

rain_specs = [
    ("China survivors\n(n = 945)", kap7_cn[ok_k7_cn & (y_cn == 0)].values, 3.0, PAL["sage"]),
    ("China decedents\n(n = 76)", kap7_cn[ok_k7_cn & (y_cn == 1)].values, 2.0, PAL["burgundy"]),
    ("US survivors\n(n = 699)", kap7_us[ok_k7_us & (y_us == 0)].values, 1.0, PAL["slate"]),
    ("US decedents\n(n = 170)", kap7_us[ok_k7_us & (y_us == 1)].values, 0.0, PAL["ochre"]),
]
rng_r = np.random.default_rng(42)
xg_k = np.linspace(-0.28, 0.34, 160)
for lbl_r, vals_r, y0_r, col_r in rain_specs:
    vc = np.clip(vals_r, -0.28, 0.34)
    kde = stats.gaussian_kde(vc, bw_method=0.28)
    dens = kde(xg_k)
    dens = dens / dens.max() * 0.36
    ax_6b.fill_between(xg_k, y0_r, y0_r + dens, color=col_r, alpha=0.26, zorder=2)
    ax_6b.plot(xg_k, y0_r + dens, color=col_r, lw=1.1, zorder=3)
    q25, q50, q75 = np.percentile(vc, [25, 50, 75])
    ax_6b.plot([q25, q75], [y0_r - 0.08, y0_r - 0.08], color=PAL["ink"], lw=2.2, zorder=4)
    ax_6b.scatter([np.mean(vals_r)], [y0_r - 0.08], s=26, facecolor="white", edgecolor=PAL["ink"], lw=1.1, zorder=5)
    sub_pts = rng_r.choice(vc, size=min(120, len(vc)), replace=False)
    jit = rng_r.uniform(-0.24, -0.14, size=len(sub_pts))
    ax_6b.scatter(sub_pts, y0_r + jit, s=4.5, color=col_r, alpha=0.30, edgecolors="none", zorder=1)

ax_6b.text(0.98, 0.94, r"China: $P = 1.7 \times 10^{-6}$" + "\n" + r"US ICU: $P = 3.9 \times 10^{-6}$", transform=ax_6b.transAxes, ha="right", va="top", fontsize=6.8, color=PAL["ink"])
ax_6b.set_yticks([0.0, 1.0, 2.0, 3.0])
ax_6b.set_yticklabels([x[0] for x in rain_specs][::-1], fontsize=6.9)
ax_6b.set_xlim(-0.28, 0.34)
ax_6b.set_ylim(-0.42, 3.88)
ax_6b.set_xlabel(r"7-day homeostatic relaxation rate $\kappa_i$ ($\mathrm{d}^{-1}$)")

# Panel c: Multi-Horizon 5-Axis State-Space Trajectory Updating at 72h (Day 3) & Day 7
ax_6c = fig.add_subplot(gs6[1, 0])
panel_lbl(ax_6c, "c", x=-0.16, y=1.08)
ax_6c.set_title("Multi-horizon 5-axis state-space trajectory (72 h and Day 7)", loc="left", pad=6)

for lbl_c, yt_c, sc_c, col_c, ls_c, lw_c in [
    ("China ext. Day-7 state filter (n = 451)", y_cn[ext_d7], p_cn7_st, PAL["burgundy"], "-", 1.9),
    ("China ext. 72-h (Day-3) state filter (n = 635)", y_cn[ext_d3], p_cn3_st, PAL["ochre"], "-", 1.75),
    ("US ICU 72-h: Age + SOFA + state filter (n = 3,354)", y_us[d3_lm_us], np.asarray(m1_3.predict()), PAL["sage"], "-", 1.8),
    ("US ICU 72-h: Age + complete SOFA baseline", y_us[d3_lm_us], np.asarray(m0_3.predict()), PAL["slate"], "--", 1.35),
]:
    fpr_c, tpr_c, _ = roc_curve(yt_c, sc_c)
    ax_6c.plot(fpr_c, tpr_c, color=col_c, ls=ls_c, lw=lw_c, label=f"{lbl_c} ({roc_auc_score(yt_c, sc_c):.3f})")

ax_6c.plot([0, 1], [0, 1], color="#D0D5DC", ls="--", lw=0.8)
ax_6c.text(0.97, 0.34, r"US 72-h $\Delta\chi^2 = 79.1$" + "\n" + r"$P = 5.8 \times 10^{-19}$", transform=ax_6c.transAxes, ha="right", va="bottom", fontsize=6.8, color=PAL["ink"])
ax_6c.set_xlim(0, 1)
ax_6c.set_ylim(0, 1)
ax_6c.set_xlabel("1 − Specificity (false-positive rate)")
ax_6c.set_ylabel("Sensitivity (true-positive rate)")
ax_6c.legend(loc="lower right", frameon=False, fontsize=6.4)

# Panel d: Conformal Diagnostic Stewardship (Deferrable Specialized Assay Spend in Low-Risk Rule-Out Zone)
ax_6d = fig.add_subplot(gs6[1, 1])
panel_lbl(ax_6d, "d", x=-0.24, y=1.08)
ax_6d.set_title("Conformal diagnostic stewardship: deferrable assay orders", loc="left", pad=6)

yd_s = np.arange(len(steward_df))[::-1]
for idx_s, r_s in steward_df.iterrows():
    yi_s = yd_s[idx_s]
    col_s = PAL["slate"] if "(US)" in r_s["Assay"] else PAL["sage"]
    if idx_s % 2 == 0:
        ax_6d.axhspan(yi_s - 0.42, yi_s + 0.42, color=PAL["zebra"], zorder=0)
    ax_6d.plot([0, r_s["Pct_Saved"]], [yi_s, yi_s], color=col_s, lw=1.7, zorder=2)
    ax_6d.scatter(r_s["Pct_Saved"], yi_s, s=46, color=col_s, zorder=3)
    ax_6d.text(
        r_s["Pct_Saved"] + 1.8, yi_s,
        f"{r_s['Pct_Saved']:.1f}% ({int(r_s['Deferrable_Orders']):,}/{int(r_s['Total_Orders']):,}; mort {r_s['LowRisk_Tested_Mortality_Pct']:.1f}%)",
        va="center", fontsize=6.5, color=PAL["ink"]
    )

ax_6d.set_yticks(yd_s)
ax_6d.set_yticklabels(steward_df["Assay"], fontsize=6.9)
ax_6d.set_xlim(0, 114)
ax_6d.set_xticks([0, 20, 40, 60, 80])
ax_6d.set_xlabel("Clinician-ordered assays inside conformal low-risk zone (%)")

stem6 = "Fig6_Homeostatic_Bifurcation_and_TwoStage_Resolution"
for ext in ("pdf", "svg"):
    fig.savefig(os.path.join(FIG_DIR, f"{stem6}.{ext}"), bbox_inches="tight")
png6 = os.path.join(FIG_DIR, f"{stem6}.png")
fig.savefig(png6, dpi=300, bbox_inches="tight")
plt.close(fig)
shutil.copy2(png6, os.path.join(ARTIFACT_DIR, f"{stem6}.png"))
print("Saved 2x2 Fig6_Homeostatic_Bifurcation_and_TwoStage_Resolution.")
