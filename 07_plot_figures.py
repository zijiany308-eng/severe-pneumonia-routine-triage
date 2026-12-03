"""Generates main manuscript figures (Figs. 1-5) from saved evaluation outputs."""

import os
import sys
import shutil
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Polygon, Rectangle

warnings.filterwarnings("ignore")

STUDY_DIR = os.environ.get("SCAP_STUDY_DIR", os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, STUDY_DIR)
from scap_opbm_core import (
    DiscoveryPreprocessor,
    PrivilegedAxisEncoderBank,
    LinearOPBM,
    FunctionalANOVAPurifiedOPBM,
    decision_curve_net_benefit,
    compute_homeostatic_lyapunov,
)

CN_DATA = os.path.join(STUDY_DIR, "clean_data_v2")
MIMIC_DIR = os.path.join(STUDY_DIR, "mimic_iv_validation")
RES_OUT = os.path.join(STUDY_DIR, "manuscript_outputs")
FIG_DIR = os.path.join(RES_OUT, "figures_npj_npg")
ARTIFACT_DIR = os.path.join(STUDY_DIR, "manuscript_outputs", "figures_npj_npg")
os.makedirs(FIG_DIR, exist_ok=True)

# Desaturated Palette (publication / Lancet inspired)
PAL = {
    "burgundy": "#A63A38",     # Primary focal / risk / proposed OPBM
    "slate": "#2B4C6F",        # Secondary benchmark / SOFA / inpatient cohort
    "sage": "#3B7A6C",         # Protective / homeostatic resolver / safe conformal
    "ochre": "#C4874F",        # Auxiliary highlight / temporal shift
    "steel": "#5C84A4",        # Light slate / secondary model
    "pewter": "#7B848C",       # Clinical baseline / CURB-65 / neutral
    "muted_red": "#C97B78",    # Soft warning / standard conformal violation
    "ink": "#1A1A1A",          # Primary text & axes
    "sub": "#4A4E54",          # Secondary labels
    "zebra": "#F5F7FA",        # Subtle alternating row tint
    "grid": "#EAECEF",         # Hairline reference grid
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.4,
    "axes.titleweight": "normal",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "axes.linewidth": 0.6,
    "axes.edgecolor": PAL["ink"],
    "axes.labelcolor": PAL["ink"],
    "xtick.color": PAL["ink"],
    "ytick.color": PAL["ink"],
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

def fmt_p(p):
    """Format P-value in authentic Nature mathematical notation ($P = 1.9 \times 10^{-46}$)."""
    if p < 1e-3:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10.0 ** exp)
        return rf"$P = {mant:.1f} \times 10^{{{exp}}}$"
    elif p < 0.01:
        return rf"$P = {p:.3f}$"
    else:
        return rf"$P = {p:.2f}$"

def panel_lbl(ax, ch, x=-0.12, y=1.09):
    ax.text(x, y, ch, transform=ax.transAxes, fontsize=11.0, fontweight="bold", va="top", ha="left", color="#000000")

def subtle_header(ax, txt):
    ax.set_title(txt, loc="left", fontsize=8.3, fontweight="bold", color=PAL["ink"], pad=6)

def bootstrap_roc_band(y_true, y_score, fpr_grid, n_boot=300, seed=42):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n = len(y_true)
    tprs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if 0 < y_true[idx].sum() < n:
            f, t, _ = roc_curve(y_true[idx], y_score[idx])
            tprs.append(np.interp(fpr_grid, f, t))
    tprs = np.array(tprs)
    return np.percentile(tprs, 2.5, axis=0), np.percentile(tprs, 97.5, axis=0)

def save_ed_fig(fig, stem):
    for ext in ("pdf", "svg"):
        fig.savefig(os.path.join(FIG_DIR, f"{stem}.{ext}"), bbox_inches="tight")
    png_p = os.path.join(FIG_DIR, f"{stem}.png")
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(png_p, os.path.join(ARTIFACT_DIR, f"{stem}.png"))
    print(f"  Saved {stem} (.pdf + .svg + .png)")

# Preload shared Chinese cohort data once
cn_meta = pd.read_parquet(os.path.join(CN_DATA, "meta_v2.parquet"))
cn_lb = pd.read_parquet(os.path.join(CN_DATA, "labs_base_v2.parquet"))
cn_ward = pd.read_parquet(os.path.join(CN_DATA, "labs_d2_ward_v2.parquet"))
cn_l7 = pd.read_parquet(os.path.join(CN_DATA, "labs_d7_v2.parquet"))

clean_all = (
    (cn_meta["admit_year"] >= 2019) & (cn_meta["excl_trauma_neuro"] == 0)
    & (cn_meta["excl_malignancy"] == 0) & (cn_meta["excl_postop"] == 0)
    & (cn_meta["excl_autoimmune_tx"] == 0)
)
has_cbc = clean_all & cn_lb["淋巴细胞绝对值"].notna() & cn_lb["中性粒细胞绝对值"].notna() & cn_lb["血小板计数"].notna()
cm, cl, cw = cn_meta[has_cbc].copy(), cn_lb[has_cbc].copy(), cn_ward[has_cbc].copy()

disc = (cm["campus"] == "总院") & (cm["admit_year"] <= 2024)
disc_pats = set(cm.loc[disc, "pat_id"])
temp_25 = (cm["campus"] == "总院") & (cm["admit_year"] >= 2025) & (~cm["pat_id"].isin(disc_pats))
geo_hq = (cm["campus"] == "虹桥院区") & (~cm["pat_id"].isin(disc_pats))
geo_bspd = cm["campus"].isin(["宝山院区", "浦东院区"]) & (~cm["pat_id"].isin(disc_pats))
ext_cn = temp_25 | geo_hq | geo_bspd

# FIGURE 1: Multi-Cohort Modality Matrix, Omics Priors & 24-Assay Immune Atlas
print("1. Rendering Fig1_Architecture_and_Omics_Anchor...")
fig = plt.figure(figsize=(13.2, 8.8), dpi=300)
gs1 = gridspec.GridSpec(2, 2, width_ratios=[1.08, 1.0], height_ratios=[1.0, 1.08], wspace=0.38, hspace=0.38)

# Panel a: publication-style Cohort & Modality Coverage Dot-Matrix (Zero Toy Boxes)
ax_1a = fig.add_subplot(gs1[0, 0])
panel_lbl(ax_1a, "a", x=-0.26, y=1.09)
subtle_header(ax_1a, "Cross-continental cohorts and assayed biological layers")

cohorts_1a = [
    ("GSE112101 primary cells", 144, [1, 0, 0, 0, 0, 0]),
    ("GSE85243 monocyte tolerance", 94, [1, 0, 0, 0, 0, 0]),
    ("UK GAinS ICU sCAP", 265, [0, 1, 0, 0, 1, 0]),
    ("GSE95233 shock pairs", 124, [0, 1, 0, 0, 0, 1]),
    ("Shanghai Discovery (19–24)", 1966, [0, 0, 1, 1, 0, 1]),
    ("Shanghai External (3 cohorts)", 2008, [0, 0, 1, 1, 0, 1]),
    ("US MIMIC-IV ICU (08–22)", 3731, [0, 0, 1, 1, 1, 1]),
]
mod_cols = ["Perturb.\nRNA-seq", "Blood\ntranscript.", "Routine\nCBC/chem", "Cytokine/\ncortisol", "Full SOFA\n+ ABG", "Serial\n7-day"]
yc = np.arange(len(cohorts_1a))[::-1]
xm = np.arange(len(mod_cols))

for r_i, (c_nm, n_val, mask_m) in enumerate(cohorts_1a):
    yi = yc[r_i]
    if r_i % 2 == 0:
        ax_1a.axhspan(yi - 0.42, yi + 0.42, color=PAL["zebra"], zorder=0)
    # Connect active modalities with a thin horizontal rail
    active_x = [j for j, v in enumerate(mask_m) if v == 1]
    if len(active_x) > 1:
        ax_1a.plot([min(active_x), max(active_x)], [yi, yi], color=PAL["slate"], lw=1.1, zorder=2)
    for j, v in enumerate(mask_m):
        if v == 1:
            col_dot = PAL["burgundy"] if r_i >= 4 else PAL["slate"]
            ax_1a.scatter(j, yi, s=52, color=col_dot, edgecolors="white", lw=0.6, zorder=3)
        else:
            ax_1a.scatter(j, yi, s=24, color="#DCE1E7", zorder=1)
    ax_1a.text(len(mod_cols) - 0.25, yi, f"n = {n_val:,}", va="center", ha="left", fontsize=7.2, color=PAL["sub"])

ax_1a.set_yticks(yc)
ax_1a.set_yticklabels([c[0] for c in cohorts_1a], fontsize=7.5)
ax_1a.set_xticks(xm)
ax_1a.set_xticklabels(mod_cols, fontsize=7.0)
ax_1a.set_xlim(-0.5, len(mod_cols) + 0.95)
ax_1a.set_ylim(-0.6, len(cohorts_1a) - 0.4)
ax_1a.spines["bottom"].set_visible(False)
ax_1a.spines["left"].set_visible(False)
ax_1a.tick_params(length=0)

# Panel b: Lower-Triangle Bubble Corrgram of NR3C1 Lineage Footprints (GSE112101)
ax_1b = fig.add_subplot(gs1[0, 1])
panel_lbl(ax_1b, "b", x=-0.18, y=1.09)
subtle_header(ax_1b, "Lineage rotation of glucocorticoid footprints (GSE112101)")
cells = ["Neutrophil", "Monocyte", "CD4+ T", "B cell", "Endothelial"]
corr_gse = np.array([
    [1.00, 0.58, 0.36, 0.34, 0.22],
    [0.58, 1.00, 0.37, 0.39, 0.28],
    [0.36, 0.37, 1.00, 0.50, 0.19],
    [0.34, 0.39, 0.50, 1.00, 0.18],
    [0.22, 0.28, 0.19, 0.18, 1.00],
])
cmap_b = plt.cm.RdYlBu_r
for i in range(len(cells)):
    for j in range(len(cells)):
        if i >= j:
            rv = corr_gse[i, j]
            sz = 340 * rv
            col_c = PAL["slate"] if i == j else cmap_b(0.50 + 0.45 * rv)
            ax_1b.scatter(j, len(cells) - 1 - i, s=sz, color=col_c, alpha=0.88 if i > j else 0.22, edgecolors=PAL["ink"], lw=0.5)
            ax_1b.text(j, len(cells) - 1 - i, f"{rv:.2f}", ha="center", va="center", fontsize=7.2, color="#111111" if rv < 0.52 or i == j else "white")
ax_1b.set_xticks(range(len(cells)))
ax_1b.set_xticklabels(cells, rotation=20, ha="right")
ax_1b.set_yticks(range(len(cells)))
ax_1b.set_yticklabels(cells[::-1])
ax_1b.set_xlim(-0.6, len(cells) - 0.4)
ax_1b.set_ylim(-0.6, len(cells) - 0.4)
ax_1b.set_xlabel("Pairwise Pearson r of 6-h methylprednisolone log2 fold-change")

# Panel c: UK GAinS ICU sCAP (E-MTAB-4421, N=265) Paired Cleveland Dumbbell Plot
ax_1c = fig.add_subplot(gs1[1, 0])
panel_lbl(ax_1c, "c", x=-0.26, y=1.08)
subtle_header(ax_1c, "European ICU severe CAP transcriptomics (GAinS, N = 265)")
gains_df = pd.read_csv(os.path.join(RES_OUT, "gains_sCAP_axis_validation.tsv"), sep="\t")
lbl_g = {
    "Tx_Lymphoid_CD4_CD8_NK": "Pan-T / NK lymphoid depletion",
    "Tx_Write_Truncation": "Chromatin write-truncation",
    "Tx_Cortisol_NR3C1_Stress": "NR3C1 glucocorticoid stress",
    "Tx_IL6_STAT3_Signaling": "IL-6 / STAT3 signaling",
    "Tx_Macrophage_Iron_Ferritin": "Macrophage ferritin / iron",
    "Tx_Neutrophil_HBP_Degran": "Neutrophil HBP / AZU1",
}
gains_df["m_auc"] = gains_df["Death28_AUC"].apply(lambda v: max(v, 1.0 - v))
gains_df["s_auc"] = gains_df["SRS1_AUC"].apply(lambda v: max(v, 1.0 - v))
gains_df = gains_df.sort_values("m_auc", ascending=True).reset_index(drop=True)
yg = np.arange(len(gains_df))

ax_1c.axvline(0.50, color=PAL["pewter"], ls=":", lw=0.8)
for idx_g, rg in gains_df.iterrows():
    if idx_g % 2 == 1:
        ax_1c.axhspan(idx_g - 0.42, idx_g + 0.42, color=PAL["zebra"], zorder=0)
    ax_1c.plot([rg["m_auc"], rg["s_auc"]], [idx_g, idx_g], color="#B8C0C8", lw=1.3, zorder=1)
    ax_1c.scatter(rg["s_auc"], idx_g, s=42, facecolor="white", edgecolor=PAL["slate"], lw=1.4, zorder=3, label="SRS1 endotype" if idx_g == 0 else "")
    ax_1c.scatter(rg["m_auc"], idx_g, s=44, color=PAL["burgundy"], zorder=4, label="28-day mortality" if idx_g == 0 else "")
    p_str = fmt_p(rg["Death28_p"])
    ax_1c.text(0.95, idx_g, f"{rg['m_auc']:.2f} ({p_str})", va="center", ha="left", fontsize=6.9, color=PAL["ink"] if rg["Death28_p"] < 0.05 else PAL["pewter"])

ax_1c.set_yticks(yg)
ax_1c.set_yticklabels([lbl_g[k] for k in gains_df["Axis"]])
ax_1c.set_xlim(0.46, 1.24)
ax_1c.set_ylim(-0.6, len(gains_df) - 0.15)
ax_1c.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
ax_1c.set_xlabel("Discrimination AUROC")
ax_1c.legend(loc="lower left", bbox_to_anchor=(0.20, 0.00), frameon=False, ncol=1, fontsize=6.8)

# Panel d: Hospital Cellular vs Humoral Immunophenotyping Landscape (N = 11,942 Clean Admissions)
ax_1d = fig.add_subplot(gs1[1, 1])
panel_lbl(ax_1d, "d", x=-0.24, y=1.08)
subtle_header(ax_1d, "Cellular vs humoral mortality dissociation (N = 11,942)")
mc_all, lwc_all = cn_meta[clean_all], cn_ward[clean_all]
atlas_specs = [
    ("IL-6 (chemiluminescent)", "白介素6", "Innate / HPA"),
    ("Serum cortisol", "皮质醇", "Innate / HPA"),
    ("CD8+ cytotoxic T count", "Tc淋巴细胞绝对值", "Cellular"),
    ("CD4+ helper T count", "Th淋巴细胞绝对值", "Cellular"),
    ("Neutrophil HBP", "肝素结合蛋白", "Innate / HPA"),
    ("Complement C4", "补体C4", "Innate / HPA"),
    ("NK cell count", "NK自然杀伤细胞绝对值", "Cellular"),
    ("Serum ferritin", "铁蛋白", "Innate / HPA"),
    ("CD19+ B cell count", "B淋巴细胞绝对值", "Spared humoral"),
    ("Serum IgA", "血免疫球蛋白A", "Spared humoral"),
    ("Serum IgM", "血免疫球蛋白M", "Spared humoral"),
    ("Serum IgG", "血免疫球蛋白G", "Spared humoral"),
]
ya = np.arange(len(atlas_specs))[::-1]
ax_1d.axvline(0.50, color=PAL["pewter"], ls=":", lw=0.8)
for idx_a, (nm_a, col_cn, grp_a) in enumerate(atlas_specs):
    yi = ya[idx_a]
    s_v = pd.to_numeric(lwc_all[col_cn], errors="coerce")
    ok_v = s_v.notna()
    yv_a = mc_all.loc[ok_v, "in_hosp_death"].values
    xv_a = s_v.loc[ok_v].values
    raw_a = roc_auc_score(yv_a, xv_a)
    abs_a = max(raw_a, 1.0 - raw_a)
    # Fast analytical Hanley-McNeil SE for clean 95% CI whisker
    n1, n0 = float(yv_a.sum()), float((1 - yv_a).sum())
    q1, q2 = abs_a / (2 - abs_a), 2 * abs_a**2 / (1 + abs_a)
    se_a = np.sqrt((abs_a * (1 - abs_a) + (n1 - 1) * (q1 - abs_a**2) + (n0 - 1) * (q2 - abs_a**2)) / (n1 * n0))
    _, pv_a = stats.mannwhitneyu(xv_a[yv_a == 1], xv_a[yv_a == 0])
    col_pt = PAL["burgundy"] if grp_a == "Innate / HPA" else (PAL["slate"] if grp_a == "Cellular" else PAL["pewter"])
    fmt_m = "o" if pv_a < 0.01 else "D"
    if idx_a % 2 == 0:
        ax_1d.axhspan(yi - 0.42, yi + 0.42, color=PAL["zebra"], zorder=0)
    ax_1d.plot([max(0.42, abs_a - 1.96 * se_a), min(0.95, abs_a + 1.96 * se_a)], [yi, yi], color=col_pt, lw=1.2, zorder=2)
    ax_1d.scatter(abs_a, yi, s=30, color=col_pt if pv_a < 0.05 else "white", edgecolor=col_pt, lw=1.2, marker=fmt_m, zorder=3)
    ax_1d.text(0.92, yi, f"n={int(ok_v.sum()):,} ({fmt_p(pv_a)})", va="center", ha="left", fontsize=6.5, color=PAL["ink"] if pv_a < 0.05 else PAL["pewter"])

ax_1d.set_yticks(ya)
ax_1d.set_yticklabels([x[0] for x in atlas_specs], fontsize=7.1)
ax_1d.set_xlim(0.42, 1.25)
ax_1d.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
ax_1d.set_xlabel("Univariate mortality AUROC (95% CI)")

save_ed_fig(fig, "Fig1_Architecture_and_Omics_Anchor")

# FIGURE 2: Selective Ordering, Dumbbell Reconstruction Gain & MAR-PPI++
print("2. Rendering Fig2_Ordering_Bias_Boundaries_and_MAR_PPI...")
sipow_df = pd.read_csv(os.path.join(RES_OUT, "sipow_selection_bias_audit.tsv"), sep="\t")
ppi_df = pd.read_csv(os.path.join(RES_OUT, "mar_ppi_plusplus_inference.tsv"), sep="\t")

fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.6), dpi=300)
plt.subplots_adjust(wspace=0.36, hspace=0.38)

# Panel a: Lollipop Plot of Selective Assay Ordering Bias
ax = axes[0, 0]
panel_lbl(ax, "a", x=-0.16)
subtle_header(ax, "Clinician selective test-ordering propensity")
ax_lbls = {"Z_IL6": "IL-6", "Z_Ferritin": "Ferritin", "Z_Cortisol": "Cortisol", "Z_HBP": "Neutrophil HBP", "Z_CD8": "CD8+ T flow", "Z_CD4": "CD4+ T flow"}
sipow_s = sipow_df.sort_values("Ordering_Selection_AUC", ascending=True).reset_index(drop=True)
yp = np.arange(len(sipow_s))
ax.axvline(0.50, color=PAL["pewter"], ls=":", lw=0.9)
for i, r in sipow_s.iterrows():
    ax.plot([0.50, r["Ordering_Selection_AUC"]], [i, i], color=PAL["slate"], lw=1.3)
    ax.scatter(r["Ordering_Selection_AUC"], i, s=46, color=PAL["slate"], zorder=3)
    pct_obs = r["Disc_Obs_N"] / 1966.0 * 100.0
    ax.text(r["Ordering_Selection_AUC"] + 0.012, i, f"{r['Ordering_Selection_AUC']:.3f} ({pct_obs:.0f}% assayed)", va="center", fontsize=7.1, color=PAL["ink"])
ax.set_yticks(yp)
ax.set_yticklabels([ax_lbls[k] for k in sipow_s["Axis"]])
ax.set_xlim(0.46, 0.92)
ax.set_xlabel("Ordering predictability from routine baseline severity (AUROC)")

# Panel b: Paired Dumbbell Plot — Multivariate Privileged Encoder vs Best Single Clinical Proxy
ax = axes[0, 1]
panel_lbl(ax, "b", x=-0.22)
subtle_header(ax, "Out-of-time immune reconstruction vs single-marker proxy")
# Exact empirical correlations from pipeline_03 / manuscript
recon_pairs = [
    ("IL-10 (>76% at LOD)", 0.120, 0.195, False),
    ("CD4 / CD8 internal ratio", 0.110, 0.169, False),
    ("Neutrophil HBP (vs ANC)", 0.367, 0.462, True),
    ("Serum cortisol (vs NLR)", 0.344, 0.475, True),
    ("Serum ferritin (vs LDH)", 0.392, 0.671, True),
    ("IL-6 (vs routine CRP)", 0.737, 0.795, True),
    ("Pan-T abundance (vs ALC)", 0.795, 0.801, True),
]
yr_b = np.arange(len(recon_pairs))
ax.axhspan(-0.45, 1.45, color="#FDF3F2", alpha=0.7, zorder=0)
ax.axvline(0.35, color=PAL["pewter"], ls=":", lw=0.8)
for idx_b, (lbl_b, r_single, r_multi, ok_flag) in enumerate(recon_pairs):
    col_b = PAL["sage"] if ok_flag else PAL["burgundy"]
    ax.plot([r_single, r_multi], [idx_b, idx_b], color=col_b, lw=1.4, zorder=2)
    ax.scatter(r_single, idx_b, s=36, facecolor="white", edgecolor=PAL["pewter"], lw=1.2, zorder=3, label="Best single routine lab" if idx_b == 6 else "")
    ax.scatter(r_multi, idx_b, s=44, color=col_b, zorder=4, label="Multivariate routine encoder" if idx_b == 6 else "")
    ax.text(r_multi + 0.02, idx_b, f"r = {r_multi:.2f}", va="center", fontsize=7.0, color=PAL["ink"] if ok_flag else PAL["burgundy"])
ax.text(0.88, 0.5, "Irreducible\nfloor", fontsize=7.0, color=PAL["burgundy"], ha="center", va="center")
ax.set_yticks(yr_b)
ax.set_yticklabels([x[0] for x in recon_pairs], fontsize=7.3)
ax.set_xlim(0.0, 1.02)
ax.set_xlabel("Out-of-time Spearman rank correlation r")
ax.legend(loc="lower right", frameon=False)

# Panel c: MAR-PPI++ vs Classical MAR-IPW Forest Plot
ax = axes[1, 0]
panel_lbl(ax, "c", x=-0.16)
subtle_header(ax, "Semiparametric population effect across N = 3,990")
yp_p = np.arange(len(ppi_df))[::-1]
off = 0.15
ax.axvline(0.0, color=PAL["pewter"], ls=":", lw=0.9)
for i in range(len(ppi_df)):
    if i % 2 == 0:
        ax.axhspan(yp_p[i] - 0.42, yp_p[i] + 0.42, color=PAL["zebra"], zorder=0)
ax.errorbar(ppi_df["IPW_Diff"], yp_p + off, xerr=1.96 * ppi_df["IPW_SE"], fmt="o", mfc="white", mec=PAL["pewter"], ecolor=PAL["pewter"], elinewidth=1.0, capsize=2.2, markersize=4.5, label="Classical MAR-IPW")
ax.errorbar(ppi_df["PPI_Diff"], yp_p - off, xerr=1.96 * ppi_df["PPI_SE"], fmt="o", color=PAL["burgundy"], ecolor=PAL["burgundy"], elinewidth=1.3, capsize=2.4, markersize=4.8, label="Cross-fitted MAR-PPI++")
ax.set_yticks(yp_p)
ax.set_yticklabels([s.replace(" (log10)", "") for s in ppi_df["Biomarker"]])
ax.set_xlabel(r"Standardized mortality shift $\mathbb{E}[Z \mid Y=1] - \mathbb{E}[Z \mid Y=0]$ (SD)")
ax.legend(loc="lower right", frameon=False)

# Panel d: Cleveland Stem-and-Dot Plot of Variance Reduction & ESS Gain (No Chunky Bars)
ax = axes[1, 1]
panel_lbl(ax, "d", x=-0.22)
subtle_header(ax, "Asymptotic variance reduction and effective sample gain")
ppi_v = ppi_df.sort_values("Variance_Reduction_Pct", ascending=True).reset_index(drop=True)
yv = np.arange(len(ppi_v))
for i, r in ppi_v.iterrows():
    if i % 2 == 1:
        ax.axhspan(i - 0.42, i + 0.42, color=PAL["zebra"], zorder=0)
    ax.plot([0, r["Variance_Reduction_Pct"]], [i, i], color=PAL["sage"], lw=1.5)
    ax.scatter(r["Variance_Reduction_Pct"], i, s=48, color=PAL["sage"], zorder=3)
    ax.text(r["Variance_Reduction_Pct"] + 1.0, i, rf"$-{r['Variance_Reduction_Pct']:.1f}\%$ ({r['Effective_Sample_Multiplier']:.2f}$\times$ ESS, $\hat{{\lambda}}^*={r['PPI_PlusPlus_Lambda']:.2f}$)", va="center", fontsize=7.0, color=PAL["ink"])
ax.set_yticks(yv)
ax.set_yticklabels([s.replace(" (log10)", "") for s in ppi_v["Biomarker"]])
ax.set_xlim(0, 58)
ax.set_xlabel("Variance reduction relative to classical MAR-IPW (%)")

save_ed_fig(fig, "Fig2_Ordering_Bias_Boundaries_and_MAR_PPI")

# FIGURE 3: 5-Axis OPBM Attribution Invariance, Shaded-CI PR, Point-Interval & DCA
print("3. Rendering Fig3_OPBM_and_fANOVA_Chinese_MultiCampus...")
vitals_cols = ["age", "male", "temp_c", "resp_rate", "heart_rate", "sbp", "dbp"]
routine_cols = [c for c in [
    "白细胞计数", "中性粒细胞绝对值", "淋巴细胞绝对值", "单核细胞绝对值", "嗜酸性粒细胞绝对值",
    "红细胞计数", "血红蛋白", "红细胞分布宽度", "血小板计数", "平均血小板体积",
    "白蛋白", "球蛋白", "前白蛋白", "总胆红素", "丙氨酸转氨酶", "天冬氨酸转氨酶",
    "肌酐", "尿素", "葡萄糖", "乳酸脱氢酶",
    "凝血酶原时间", "国际标准化比率", "部分凝血活酶时间", "纤维蛋白原定量", "D-二聚体",
    "全血C反应蛋白", "降钙素原"
] if c in cl.columns]
X35 = pd.concat([cm[vitals_cols], cl[routine_cols]], axis=1)
X35["NLR"] = np.log1p(cl["中性粒细胞绝对值"] / (cl["淋巴细胞绝对值"] + 0.05))
X35["log_CRP"] = np.log1p(np.maximum(cl["全血C反应蛋白"], 0))
X35["log_PCT"] = np.log1p(np.maximum(cl["降钙素原"], 0))
X35["log_Ddimer"] = np.log1p(np.maximum(cl["D-二聚体"], 0))

prep35 = DiscoveryPreprocessor().fit(X35.loc[disc])
X35_std = prep35.transform(X35)
gt_d6 = {
    "Z_IL6": np.log10(np.maximum(cw.loc[disc, "白介素6"].combine_first(cw.loc[disc, "白细胞介素-6"]), 0.5)),
    "Z_Ferritin": np.log10(np.maximum(cw.loc[disc, "铁蛋白"], 1.0)),
    "Z_Cortisol": np.log10(np.maximum(cw.loc[disc, "皮质醇"], 1.0)),
    "Z_HBP": np.log10(np.maximum(cw.loc[disc, "肝素结合蛋白"], 0.5)),
    "Z_CD8": np.log10(np.maximum(cw.loc[disc, "Tc淋巴细胞绝对值"], 1.0)),
    "Z_CD4": np.log10(np.maximum(cw.loc[disc, "Th淋巴细胞绝对值"], 1.0)),
}
bank35 = PrivilegedAxisEncoderBank(weighting="sipow").fit(X35_std.loc[disc], gt_d6)
Z5_cn = bank35.transform_5axis(X35_std)

y_d = cm.loc[disc, "in_hosp_death"].values
yr_d = cm.loc[disc, "admit_year"].values
lin_cn = LinearOPBM().fit(Z5_cn.loc[disc], X35_std.loc[disc], y_d)
fan_cn = FunctionalANOVAPurifiedOPBM().fit(Z5_cn.loc[disc], X35_std.loc[disc], y_d, yr_d)
curb_c = ["age", "resp_rate", "heart_rate", "sbp", "dbp", "尿素", "肌酐"]
clf_curb_cn = LogisticRegression(C=1.0, max_iter=500).fit(X35_std.loc[disc, curb_c], y_d)
clf_hgb_cn = HistGradientBoostingClassifier(max_iter=120, max_depth=3, learning_rate=0.05, min_samples_leaf=25, l2_regularization=10.0, random_state=42).fit(X35_std.loc[disc], y_d)

fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.8), dpi=300)
plt.subplots_adjust(wspace=0.30, hspace=0.36)

# Panel a: Horizontal Paired Stem Plot for Zero Concept Leakage (Replacing Chunky Bars)
ax = axes[0, 0]
panel_lbl(ax, "a", x=-0.18)
subtle_header(ax, "Attribution invariance under orthogonal projection")
w_pure = lin_cn.pure_clf_.coef_[0]
w_opbm = lin_cn.clf_.coef_[0][:5]
names5 = ["IL-6 axis", "Cortisol axis", "Ferritin axis", "HBP axis", "Pan-T axis"]
ord5 = [0, 2, 1, 3, 4]
y5 = np.arange(len(names5))[::-1]
ax.axvline(0.0, color=PAL["pewter"], ls=":", lw=0.9)
for k_i, idx_5 in enumerate(ord5):
    yi = y5[k_i]
    if k_i % 2 == 0:
        ax.axhspan(yi - 0.42, yi + 0.42, color=PAL["zebra"], zorder=0)
    ax.plot([0, w_pure[idx_5]], [yi + 0.12, yi + 0.12], color=PAL["slate"], lw=1.2)
    ax.scatter(w_pure[idx_5], yi + 0.12, s=38, facecolor="white", edgecolor=PAL["slate"], lw=1.3, zorder=3, label="Pure 5-axis bottleneck" if k_i == 0 else "")
    ax.plot([0, w_opbm[idx_5]], [yi - 0.12, yi - 0.12], color=PAL["burgundy"], lw=1.4)
    ax.scatter(w_opbm[idx_5], yi - 0.12, s=40, color=PAL["burgundy"], zorder=4, label=rf"OPBM ($+\mathbf{{R}}_\perp$, $r={lin_cn.attribution_corr_:.4f}$)" if k_i == 0 else "")
ax.set_yticks(y5)
ax.set_yticklabels([names5[k] for k in range(len(names5))])
ax.set_xlabel(r"Standardized log-odds coefficient $\theta_k$")
ax.legend(loc="lower right", frameon=False)

# Panel b: Precision-Recall Curves with Shaded 95% Bootstrap CI Band on Pooled External (N=2,008)
ax = axes[0, 1]
panel_lbl(ax, "b", x=-0.15)
subtle_header(ax, "Out-of-sample precision–recall (N = 2,008 external)")
ye_cn = cm.loc[ext_cn, "in_hosp_death"].values
p_lin_ext = lin_cn.predict_proba(Z5_cn.loc[ext_cn], X35_std.loc[ext_cn])
p_fan_ext = fan_cn.predict_proba(Z5_cn.loc[ext_cn], X35_std.loc[ext_cn])
p_hgb_ext = clf_hgb_cn.predict_proba(X35_std.loc[ext_cn])[:, 1]
p_curb_ext = clf_curb_cn.predict_proba(X35_std.loc[ext_cn, curb_c])[:, 1]

# Bootstrap PR ribbon for 5-Axis Linear-OPBM
rec_grid = np.linspace(0.02, 0.98, 80)
rng_b = np.random.default_rng(42)
pr_boots = []
for _ in range(250):
    bi = rng_b.integers(0, len(ye_cn), len(ye_cn))
    if 5 < ye_cn[bi].sum() < len(ye_cn):
        pr_b, rc_b, _ = precision_recall_curve(ye_cn[bi], p_lin_ext[bi])
        pr_boots.append(np.interp(rec_grid, rc_b[::-1], pr_b[::-1]))
pr_lo, pr_hi = np.percentile(pr_boots, [5, 95], axis=0)
ax.fill_between(rec_grid, pr_lo, pr_hi, color=PAL["burgundy"], alpha=0.12)

for lbl, pr_p, col, ls, lw in [
    ("5-axis Linear-OPBM", p_lin_ext, PAL["burgundy"], "-", 1.9),
    ("5-axis fANOVA-OPBM", p_fan_ext, PAL["sage"], "-", 1.5),
    ("35-variable gradient boosting", p_hgb_ext, PAL["slate"], "--", 1.4),
    ("CURB-65 clinical proxy", p_curb_ext, PAL["pewter"], ":", 1.3),
]:
    prec, rec, _ = precision_recall_curve(ye_cn, pr_p)
    ap = average_precision_score(ye_cn, pr_p)
    ax.plot(rec, prec, color=col, ls=ls, lw=lw, label=f"{lbl} (AUPRC {ap:.3f})")
ax.axhline(ye_cn.mean(), color="#B0B7C0", ls="--", lw=0.8)
ax.set_xlim(0, 1.0)
ax.set_ylim(0, 0.85)
ax.set_xlabel("Sensitivity (recall)")
ax.set_ylabel("Positive predictive value (precision)")
ax.legend(loc="upper right", frameon=False)

# Panel c: Point-and-Whisker External Benchmark Across All Three External Cohorts (No Chunky Bars)
ax = axes[1, 0]
panel_lbl(ax, "c", x=-0.18)
subtle_header(ax, "Out-of-sample AUROC across external cohorts")
coh_list = [
    ("Main 2025 temporal\n(N = 414)", temp_25),
    ("Hongqiao Campus\n(N = 1,183)", geo_hq),
    ("Baoshan + Pudong\n(N = 411)", geo_bspd),
    ("Pooled external\n(N = 2,008)", ext_cn),
]
mod_c_list = [
    ("CURB-65 proxy", lambda m_k: clf_curb_cn.predict_proba(X35_std.loc[m_k, curb_c])[:, 1], PAL["pewter"], "D", -0.18),
    ("35-var gradient boosting", lambda m_k: clf_hgb_cn.predict_proba(X35_std.loc[m_k])[:, 1], PAL["slate"], "s", -0.06),
    ("Linear-OPBM", lambda m_k: lin_cn.predict_proba(Z5_cn.loc[m_k], X35_std.loc[m_k]), PAL["sage"], "^", +0.06),
    ("fANOVA-OPBM", lambda m_k: fan_cn.predict_proba(Z5_cn.loc[m_k], X35_std.loc[m_k]), PAL["burgundy"], "o", +0.18),
]
yc_p = np.arange(len(coh_list))[::-1]
for ci, (clbl, cmask) in enumerate(coh_list):
    yi = yc_p[ci]
    if ci % 2 == 0:
        ax.axhspan(yi - 0.38, yi + 0.38, color=PAL["zebra"], zorder=0)
    yt_c = cm.loc[cmask, "in_hosp_death"].values
    for mlbl, fn_p, mcol, mmk, moff in mod_c_list:
        pv_c = fn_p(cmask)
        auc_c = roc_auc_score(yt_c, pv_c)
        # Bootstrap 95% CI
        b_aucs = []
        for _ in range(250):
            bi = rng_b.integers(0, len(yt_c), len(yt_c))
            if 0 < yt_c[bi].sum() < len(yt_c):
                b_aucs.append(roc_auc_score(yt_c[bi], pv_c[bi]))
        lo_c, hi_c = np.percentile(b_aucs, [2.5, 97.5])
        ax.errorbar(auc_c, yi + moff, xerr=[[auc_c - lo_c], [hi_c - auc_c]], fmt=mmk, color=mcol, elinewidth=0.95, capsize=2.0, markersize=4.2, label=mlbl if ci == 0 else "")
ax.set_yticks(yc_p)
ax.set_yticklabels([x[0] for x in coh_list])
ax.set_xlim(0.64, 1.00)
ax.set_xlabel("Out-of-sample mortality AUROC (95% CI)")
ax.legend(loc="lower left", frameon=False, fontsize=6.8)

# Panel d: Decision Curve Analysis with Subtle Shaded Net Benefit Gain
ax = axes[1, 1]
panel_lbl(ax, "d", x=-0.15)
subtle_header(ax, "Decision curve net benefit (N = 2,008 external)")
ths = np.linspace(0.01, 0.35, 70)
nb_opbm, nb_all = decision_curve_net_benefit(ye_cn, p_lin_ext, ths)
nb_hgb, _ = decision_curve_net_benefit(ye_cn, p_hgb_ext, ths)
nb_curb, _ = decision_curve_net_benefit(ye_cn, p_curb_ext, ths)
ax.fill_between(ths * 100, np.maximum(nb_curb, 0), np.maximum(nb_opbm, 0), color=PAL["burgundy"], alpha=0.09)
ax.plot(ths * 100, nb_opbm, color=PAL["burgundy"], lw=1.9, label="5-axis OPBM")
ax.plot(ths * 100, nb_hgb, color=PAL["slate"], lw=1.4, ls="--", label="35-variable gradient boosting")
ax.plot(ths * 100, nb_curb, color=PAL["pewter"], lw=1.3, ls=":", label="CURB-65 proxy")
ax.plot(ths * 100, nb_all, color="#B0B7C0", lw=1.0, ls="-.", label="Intervene in all")
ax.axhline(0, color=PAL["ink"], lw=0.7, label="Intervene in none")
ax.set_xlim(1, 35)
ax.set_ylim(-0.008, 0.054)
ax.set_xlabel("Clinical risk threshold (%)")
ax.set_ylabel("Standardized net benefit")
ax.legend(loc="upper right", frameon=False)

save_ed_fig(fig, "Fig3_OPBM_and_fANOVA_Chinese_MultiCampus")

# FIGURE 4: US MIMIC-IV Split Twin Construct Panels, Shaded ROC & Zebra Forest
print("4. Rendering Fig4_US_MIMIC_IV_CrossNational_Validation...")
us_m = pd.read_parquet(os.path.join(MIMIC_DIR, "us_mimic_validated_cohort.parquet"))
or5_df = pd.read_csv(os.path.join(RES_OUT, "us_mimic_5axis_multivariable_aOR.tsv"), sep="\t")
fair_df = pd.read_csv(os.path.join(RES_OUT, "subgroup_fairness_and_precovid_audit.tsv"), sep="\t")

fig = plt.figure(figsize=(13.2, 9.2), dpi=300)
gs4_outer = gridspec.GridSpec(2, 2, wspace=0.34, hspace=0.36)

# Panel a: Split Twin Small-Multiples (Ferritin left, Cortisol right — ZERO Dual-Y-Axis Clutter)
gs4_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs4_outer[0, 0], wspace=0.32)
ax_4a1 = fig.add_subplot(gs4_a[0])
ax_4a2 = fig.add_subplot(gs4_a[1])
panel_lbl(ax_4a1, "a", x=-0.30, y=1.10)

for sub_ax, u_col, z_col, col_, ttl_s, y_lbl in [
    (ax_4a1, "us_ferritin", "Z_Ferritin", PAL["slate"], "Boston ferritin (n = 670)", r"Measured $\log_{10}$ ferritin (ng/mL)"),
    (ax_4a2, "us_cortisol", "Z_Cortisol", PAL["burgundy"], "Boston cortisol (n = 155)", r"Measured $\log_{10}$ cortisol ($\mu$g/dL)"),
]:
    ok_u = us_m[u_col].notna() & (us_m[u_col] > 0)
    xv = us_m.loc[ok_u, z_col].values
    yv = np.log10(us_m.loc[ok_u, u_col].values)
    rs_u, ps_u = stats.spearmanr(xv, yv)
    sub_ax.scatter(xv, yv, s=10, alpha=0.18, color=col_, edgecolors="none", zorder=1)
    # Decile/quintile binned means ± SEM (signature publication visual clarity)
    n_bins = 8 if ok_u.sum() > 300 else 5
    qs = np.quantile(xv, np.linspace(0, 1, n_bins + 1))
    bx, by, be = [], [], []
    for bi in range(n_bins):
        m_b = (xv >= qs[bi]) & (xv <= qs[bi + 1]) if bi == n_bins - 1 else (xv >= qs[bi]) & (xv < qs[bi + 1])
        if m_b.sum() >= 5:
            bx.append(np.median(xv[m_b]))
            by.append(np.mean(yv[m_b]))
            be.append(stats.sem(yv[m_b]))
    sub_ax.errorbar(bx, by, yerr=be, fmt="o", color=col_, markersize=4.2, elinewidth=1.1, capsize=2.2, zorder=4)
    # Analytical OLS line + 95% confidence band
    sl_u, ic_u = np.polyfit(xv, yv, 1)
    xg_u = np.linspace(np.percentile(xv, 2), np.percentile(xv, 98), 80)
    yg_u = sl_u * xg_u + ic_u
    res_sd = np.std(yv - (sl_u * xv + ic_u))
    se_line = res_sd * np.sqrt(1.0 / len(xv) + (xg_u - np.mean(xv))**2 / np.sum((xv - np.mean(xv))**2))
    sub_ax.fill_between(xg_u, yg_u - 1.96 * se_line, yg_u + 1.96 * se_line, color=col_, alpha=0.16, zorder=2)
    sub_ax.plot(xg_u, yg_u, color=col_, lw=1.6, zorder=3)
    sub_ax.set_title(ttl_s, loc="left", fontsize=7.8, fontweight="bold")
    sub_ax.set_xlabel("Shanghai inferred score (SD)", fontsize=7.3)
    sub_ax.set_ylabel(y_lbl, fontsize=7.4)
    sub_ax.text(0.05, 0.93, f"$r = {rs_u:+.2f}$\n{fmt_p(ps_u)}", transform=sub_ax.transAxes, va="top", fontsize=6.9, color=PAL["ink"])

# Panel b: Square-Aspect ROC with Shaded 95% CI Ribbon in US ABG + Full SOFA Subset (N=2,692)
ax_4b = fig.add_subplot(gs4_outer[0, 1])
panel_lbl(ax_4b, "b", x=-0.15, y=1.10)
subtle_header(ax_4b, "Incremental discrimination over complete SOFA + ABG (US N = 2,692)")
abg_m = us_m["pao2_fio2"].notna() & us_m["lactate_max"].notna()
abg_sub = pd.DataFrame({
    "dead": us_m.loc[abg_m, "in_hosp_death"].values,
    "CURB65": us_m.loc[abg_m, "CURB65_full"].values,
    "SOFA": us_m.loc[abg_m, "SOFA_full"].values,
    "pf_100": us_m.loc[abg_m, "pao2_fio2"].values / 100.0,
    "lactate": us_m.loc[abg_m, "lactate_max"].values,
    "logit_opbm": us_m.loc[abg_m, "logit_OPBM_ZeroShot"].values,
})
mb0 = smf.logit("dead ~ CURB65 + SOFA + pf_100 + lactate", data=abg_sub).fit(disp=False)
mb1 = smf.logit("dead ~ CURB65 + SOFA + pf_100 + lactate + logit_opbm", data=abg_sub).fit(disp=False)
lrt_p = stats.chi2.sf(2.0 * (mb1.llf - mb0.llf), 1)

fpr_g = np.linspace(0, 1, 100)
lo_b, hi_b = bootstrap_roc_band(abg_sub["dead"].values, np.asarray(mb1.predict()), fpr_g, n_boot=250)
ax_4b.fill_between(fpr_g, lo_b, hi_b, color=PAL["burgundy"], alpha=0.12)

for lbl, sc_r, col, ls, lw in [
    (f"+ Shanghai OPBM ({fmt_p(lrt_p)})", np.asarray(mb1.predict()), PAL["burgundy"], "-", 1.9),
    ("SOFA + CURB-65 + PaO2/FiO2 + lactate", np.asarray(mb0.predict()), PAL["slate"], "-.", 1.5),
    ("Complete 6-organ SOFA", abg_sub["SOFA"].values, PAL["steel"], "--", 1.3),
    ("Complete 5-point CURB-65", abg_sub["CURB65"].values, PAL["pewter"], ":", 1.2),
]:
    fpr, tpr, _ = roc_curve(abg_sub["dead"].values, sc_r)
    ax_4b.plot(fpr, tpr, color=col, ls=ls, lw=lw, label=f"{lbl} ({roc_auc_score(abg_sub['dead'].values, sc_r):.3f})")
ax_4b.plot([0, 1], [0, 1], color="#D0D5DC", ls="--", lw=0.8)
ax_4b.set_xlim(0, 1)
ax_4b.set_ylim(0, 1)
ax_4b.set_xlabel("1 − Specificity (false-positive rate)")
ax_4b.set_ylabel("Sensitivity (true-positive rate)")
ax_4b.legend(loc="lower right", frameon=False, fontsize=6.9)

# Panel c: Zebra-Striped 5-Axis Multivariable Forest Plot Adjusted for SOFA + ABG
ax_4c = fig.add_subplot(gs4_outer[1, 0])
panel_lbl(ax_4c, "c", x=-0.22, y=1.08)
subtle_header(ax_4c, "Multivariable effect adjusted for SOFA, CURB-65 and ABG")
plot_vars5 = [
    ("Z_Cortisol", "Inferred cortisol axis"),
    ("Z_IL6", "Inferred IL-6 axis"),
    ("Z_Ferritin", "Inferred ferritin axis"),
    ("Z_HBP", "Inferred HBP axis"),
    ("Z_Tcell", "Inferred pan-T axis"),
    ("SOFA", "Complete SOFA (per point)"),
    ("lactate", "Arterial lactate (mmol/L)"),
]
yp5 = np.arange(len(plot_vars5))[::-1]
or5_map = or5_df.set_index("Variable").to_dict("index")
ax_4c.axvline(1.0, color=PAL["pewter"], ls=":", lw=0.9)
for idx_v, (vk, vlbl) in enumerate(plot_vars5):
    yp_i = yp5[idx_v]
    if idx_v % 2 == 0:
        ax_4c.axhspan(yp_i - 0.42, yp_i + 0.42, color=PAL["zebra"], zorder=0)
    rv = or5_map[vk]
    ov, cl_v, ch_v, pv = rv["aOR"], rv["CI_Low"], rv["CI_High"], rv["p_value"]
    col_v = PAL["burgundy"] if (pv < 0.05 and ov > 1) else (PAL["slate"] if (pv < 0.05 and ov < 1) else PAL["pewter"])
    ax_4c.errorbar(ov, yp_i, xerr=[[ov - cl_v], [ch_v - ov]], fmt="o", mfc=col_v if pv < 0.05 else "white", mec=col_v, ecolor=col_v, elinewidth=1.2, capsize=2.2, markersize=4.6)
    ax_4c.text(1.94, yp_i, f"{ov:.2f} ({cl_v:.2f}–{ch_v:.2f}), {fmt_p(pv)}", va="center", ha="left", fontsize=6.9, color=PAL["ink"] if pv < 0.05 else PAL["pewter"])
ax_4c.set_yticks(yp5)
ax_4c.set_yticklabels([x[1] for x in plot_vars5])
ax_4c.set_xlim(0.52, 3.05)
ax_4c.set_xticks([0.6, 1.0, 1.4, 1.8])
ax_4c.set_xlabel("Adjusted odds ratio (95% CI)")

# Panel d: Zebra-Striped Pre-COVID (2008-2019) & Demographic Subgroup Forest Plot
ax_4d = fig.add_subplot(gs4_outer[1, 1])
panel_lbl(ax_4d, "d", x=-0.24, y=1.08)
subtle_header(ax_4d, "Pre-COVID-19 era and demographic subgroup audit")
us_fair = fair_df[fair_df["Country"] == "US MIMIC-IV"].reset_index(drop=True)
yf_p = np.arange(len(us_fair))[::-1]
short_sg = [
    "Pre-COVID 2008–19 (n = 3,122)",
    "Pandemic 2020–22 (n = 609)",
    "Female (n = 1,690)",
    "Male (n = 2,041)",
    "Age < 65 yr (n = 1,533)",
    "Age 65–79 yr (n = 1,268)",
    "Age ≥ 80 yr (n = 930)",
]
for i in range(len(us_fair)):
    if i % 2 == 0:
        ax_4d.axhspan(yf_p[i] - 0.42, yf_p[i] + 0.42, color=PAL["zebra"], zorder=0)
ax_4d.errorbar(us_fair["OPBM_AUROC"], yf_p + 0.11, xerr=[us_fair["OPBM_AUROC"] - us_fair["CI_Low"], us_fair["CI_High"] - us_fair["OPBM_AUROC"]], fmt="o", color=PAL["burgundy"], elinewidth=1.15, capsize=2.2, markersize=4.6, label="Zero-shot 5-axis OPBM")
ax_4d.scatter(us_fair["SOFA_AUROC"], yf_p - 0.13, marker="s", s=22, color=PAL["slate"], label="Complete 6-organ SOFA")
ax_4d.scatter(us_fair["CURB65_AUROC"], yf_p - 0.13, marker="D", s=20, facecolor="white", edgecolor=PAL["pewter"], lw=1.1, label="Complete 5-point CURB-65")
ax_4d.set_yticks(yf_p)
ax_4d.set_yticklabels(short_sg)
ax_4d.set_xlim(0.54, 0.84)
ax_4d.set_xlabel("Mortality AUROC (95% CI)")
ax_4d.legend(loc="lower right", frameon=False, fontsize=6.9)

save_ed_fig(fig, "Fig4_US_MIMIC_IV_CrossNational_Validation")

# FIGURE 5: Dumbbell Conformal Shift & Stacked Non-Crossing 15-Year ACI Stream
print("5. Rendering Fig5_Conformal_Regimes_and_Online_ACI...")
cp_cn = pd.read_csv(os.path.join(RES_OUT, "weighted_conformal_triage_results.tsv"), sep="\t")
aci_era = pd.read_csv(os.path.join(RES_OUT, "us_mimic_online_aci_by_era.tsv"), sep="\t")
aci_stream = pd.read_parquet(os.path.join(RES_OUT, "us_mimic_online_aci_stream.parquet"))

fig = plt.figure(figsize=(12.8, 8.8), dpi=300)
gs5_top = gridspec.GridSpec(2, 2, height_ratios=[0.95, 1.25], hspace=0.38, wspace=0.30)

# Panel a: Paired Vertical Dumbbell / Point-Drop Plot (Replacing Fat Coral/Green Bars)
ax_5a = fig.add_subplot(gs5_top[0, 0])
panel_lbl(ax_5a, "a", x=-0.16, y=1.10)
subtle_header(ax_5a, "Same-tier hospital acuity drift (China external)")
c_names_cp = ["Temporal Val (Main 2025)", "Geographic Val A (Hongqiao)", "Geographic Val B (Baoshan+Pudong)"]
c_disp_cp = ["Main 2025\ntemporal", "Hongqiao\nCampus", "Baoshan +\nPudong"]
std_fnr = [float(cp_cn[(cp_cn["Cohort"] == c) & (cp_cn["Method"].str.startswith("Standard"))]["Empirical_FNR"].values[0]) * 100 for c in c_names_cp]
shf_fnr = [float(cp_cn[(cp_cn["Cohort"] == c) & (cp_cn["Method"].str.startswith("Shift"))]["Empirical_FNR"].values[0]) * 100 for c in c_names_cp]
x_cp = np.arange(len(c_names_cp))

ax_5a.axhspan(0, 8.0, color=PAL["sage"], alpha=0.08, zorder=0)
ax_5a.axhline(8.0, color=PAL["burgundy"], ls="--", lw=1.0, label=r"Safety ceiling ($\alpha = 8.0\%$)")
for xi, v1, v2 in zip(x_cp, std_fnr, shf_fnr):
    ax_5a.plot([xi - 0.12, xi + 0.12], [v1, v2], color="#B8C0C8", lw=1.3, zorder=2)
    ax_5a.scatter(xi - 0.12, v1, s=48, facecolor="white" if v1 <= 8 else PAL["burgundy"], edgecolor=PAL["burgundy"], lw=1.3, zorder=3, label="Standard exchangeable" if xi == 0 else "")
    ax_5a.scatter(xi + 0.12, v2, s=48, color=PAL["sage"], zorder=4, label="Shift-weighted (0 labels)" if xi == 0 else "")
    ax_5a.text(xi - 0.14, v1 + 0.9, f"{v1:.1f}%", ha="center", fontsize=7.1, color=PAL["burgundy"] if v1 > 8 else PAL["sub"])
    ax_5a.text(xi + 0.14, v2 + 0.9, f"{v2:.1f}%", ha="center", fontsize=7.1, color=PAL["sage"])
ax_5a.set_xticks(x_cp)
ax_5a.set_xticklabels(c_disp_cp)
ax_5a.set_xlim(-0.55, 2.55)
ax_5a.set_ylim(-0.8, 21.0)
ax_5a.set_ylabel("Empirical missed-death rate (%)")
ax_5a.legend(loc="upper right", frameon=False, fontsize=6.9)

# Panel b: Era-by-Era Ward-to-ICU Collider Shift Trajectory
ax_5b = fig.add_subplot(gs5_top[0, 1])
panel_lbl(ax_5b, "b", x=-0.15, y=1.10)
subtle_header(ax_5b, "Ward-to-ICU collider shift across 5 eras (US MIMIC-IV)")
xe = np.arange(len(aci_era))
ax_5b.axhspan(0, 8.0, color=PAL["sage"], alpha=0.08, zorder=0)
ax_5b.axhline(8.0, color=PAL["ink"], ls="--", lw=0.9, label=r"Target ceiling ($\alpha = 8.0\%$)")
ax_5b.plot(xe, aci_era["Static_FNR"] * 100, "o--", mfc="white", mec=PAL["slate"], color=PAL["slate"], lw=1.3, markersize=4.8, label="Static Shanghai threshold")
ax_5b.plot(xe, aci_era["Online_ACI_FNR"] * 100, "o-", color=PAL["burgundy"], lw=1.8, markersize=5.0, label="Delayed-feedback online ACI")
ax_5b.text(0.03, 0.91, "Unlabeled shift-weighting under ICU collider shift: FNR = 33.9%", transform=ax_5b.transAxes, fontsize=6.9, color=PAL["sub"])
ax_5b.set_xticks(xe)
ax_5b.set_xticklabels([s.replace(" - ", "–") for s in aci_era["Era"]])
ax_5b.set_ylim(0, 19.8)
ax_5b.set_ylabel("Empirical missed-death rate (%)")
ax_5b.legend(loc="lower left", frameon=False, fontsize=6.9)

# Panel c: Stacked Non-Crossing Twin-Track Streaming Plot (Top: FNR convergence; Bottom: Threshold tau_t)
gs5_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs5_top[1, :], height_ratios=[1.35, 0.75], hspace=0.14)
ax_5c_top = fig.add_subplot(gs5_c[0])
ax_5c_bot = fig.add_subplot(gs5_c[1], sharex=ax_5c_top)
panel_lbl(ax_5c_top, "c", x=-0.065, y=1.16)
subtle_header(ax_5c_top, r"15-year causal delayed-feedback adaptation ($\mathrm{disch}_s \leq \mathrm{admit}_t$, zero weight retraining)")

seq = aci_stream["patient_seq"].values
tau_v = aci_stream["tau_t"].values
y_d_seq = aci_stream["y_death"].values
ro_seq = aci_stream["ruled_out"].values
pos_mask_seq = y_d_seq == 1
cum_fnr = np.cumsum(ro_seq[pos_mask_seq]) / np.arange(1, pos_mask_seq.sum() + 1) * 100.0
pos_seq_x = seq[pos_mask_seq]

for sub_c in (ax_5c_top, ax_5c_bot):
    sub_c.axvspan(3122, 3731, color=PAL["ochre"], alpha=0.13, zorder=0)

ax_5c_top.axhspan(0, 8.0, color=PAL["sage"], alpha=0.07, zorder=0)
ax_5c_top.axhline(8.0, color=PAL["ink"], ls="--", lw=0.9, label=r"Nominal target $\alpha = 8.0\%$ (steady-state 7.8%)")
ax_5c_top.plot(pos_seq_x, cum_fnr, color=PAL["burgundy"], lw=1.7, label="Cumulative empirical missed-death rate (%)")
ax_5c_top.text(3425, 13.8, "2020–22 surge\n(16.5% → 26.3% mort.)", ha="center", fontsize=6.8, color=PAL["sub"])
ax_5c_top.set_ylim(0, 17.5)
ax_5c_top.set_ylabel("Cumulative FNR (%)")
ax_5c_top.legend(loc="upper center", bbox_to_anchor=(0.48, 0.99), frameon=False, fontsize=7.1)
plt.setp(ax_5c_top.get_xticklabels(), visible=False)

ax_5c_bot.plot(seq, tau_v, color=PAL["slate"], lw=1.1)
ax_5c_bot.fill_between(seq, 0, tau_v, color=PAL["slate"], alpha=0.10)
ax_5c_bot.set_xlim(1, len(seq))
ax_5c_bot.set_ylim(0, 0.12)
ax_5c_bot.set_ylabel(r"Cutoff $\tau_t$")
ax_5c_bot.set_xlabel("Chronological US MIMIC-IV ICU pneumonia admission sequence (t = 1 … 3,731; 2008–2022)")

save_ed_fig(fig, "Fig5_Conformal_Regimes_and_Online_ACI")

# FIGURE 6: Raincloud / Half-Violin Distribution, Slope Plot & Shaded ROC
print("6. Rendering Fig6_Homeostatic_Bifurcation_and_TwoStage_Resolution...")
lm7_mask = (disc | ext_cn) & (cm["los_days"] >= 7.0)
cn_dyn_all = pd.DataFrame({
    "is_ext": ext_cn.loc[lm7_mask].astype(int),
    "dead": cm.loc[lm7_mask, "in_hosp_death"],
    "opbm_logit0": fan_cn.decision_function(Z5_cn.loc[lm7_mask], X35_std.loc[lm7_mask]),
    "opbm_prob0": fan_cn.predict_proba(Z5_cn.loc[lm7_mask], X35_std.loc[lm7_mask]),
    "alc0": cl.loc[lm7_mask, "淋巴细胞绝对值"],
    "neut0": cl.loc[lm7_mask, "中性粒细胞绝对值"],
    "plt0": cl.loc[lm7_mask, "血小板计数"],
    "alc7": cn_l7[has_cbc].loc[lm7_mask, "淋巴细胞绝对值"],
    "neut7": cn_l7[has_cbc].loc[lm7_mask, "中性粒细胞绝对值"],
    "plt7": cn_l7[has_cbc].loc[lm7_mask, "血小板计数"],
}).dropna()
v0_c, v7_c, kap_c = compute_homeostatic_lyapunov(cn_dyn_all["alc0"], cn_dyn_all["neut0"], cn_dyn_all["plt0"], cn_dyn_all["alc7"], cn_dyn_all["neut7"], cn_dyn_all["plt7"], 5.0)
cn_dyn_all["V0"], cn_dyn_all["kappa_relax"] = v0_c, kap_c

us_dyn = pd.read_csv(os.path.join(RES_OUT, "us_mimic_lyapunov_7d.tsv"), sep="\t", index_col=0)
us_dyn.index = us_dyn.index.astype(str)
us_dyn["opbm_logit0"] = us_m.loc[us_dyn.index, "logit_OPBM_ZeroShot"].values

fig = plt.figure(figsize=(13.4, 4.5), dpi=300)
gs6 = gridspec.GridSpec(1, 3, width_ratios=[1.25, 0.90, 1.0], wspace=0.32)

# Panel a: Authentic Raincloud (Right Half-Violin + Slim Box + Jittered Strip) Straddling kappa = 0
ax_6a = fig.add_subplot(gs6[0])
panel_lbl(ax_6a, "a", x=-0.16, y=1.10)
subtle_header(ax_6a, r"7-day relaxation distribution across $\kappa = 0$")

rain_groups = [
    ("China\nsurvivors\n(n=929)", cn_dyn_all.loc[cn_dyn_all["dead"]==0, "kappa_relax"].values, PAL["sage"]),
    ("China\ndecedent\n(n=92)", cn_dyn_all.loc[cn_dyn_all["dead"]==1, "kappa_relax"].values, PAL["burgundy"]),
    ("US ICU\nsurvivors\n(n=672)", us_dyn.loc[us_dyn["dead"]==0, "kappa_relax"].values, PAL["slate"]),
    ("US ICU\ndecedent\n(n=197)", us_dyn.loc[us_dyn["dead"]==1, "kappa_relax"].values, "#8C2D2B"),
]
ax_6a.axhline(0.0, color=PAL["ink"], ls="--", lw=0.95, zorder=1)
rng_j = np.random.default_rng(101)

for idx_r, (glbl, raw_vals, gcol) in enumerate(rain_groups):
    mv = float(np.mean(raw_vals))
    gvals = np.clip(raw_vals, -0.32, 0.32)
    # Right half-violin KDE
    kde = stats.gaussian_kde(gvals, bw_method=0.35)
    yg_v = np.linspace(np.percentile(gvals, 1), np.percentile(gvals, 99), 120)
    dens = kde(yg_v)
    dens = dens / dens.max() * 0.28
    verts = [(idx_r + 0.04, yg_v[0])] + list(zip(idx_r + 0.04 + dens, yg_v)) + [(idx_r + 0.04, yg_v[-1])]
    ax_6a.add_patch(Polygon(verts, facecolor=gcol, alpha=0.28, edgecolor=gcol, lw=0.8, zorder=2))

    # Left jittered sub-sample strip
    sub_v = gvals if len(gvals) <= 130 else rng_j.choice(gvals, size=130, replace=False)
    jx = idx_r - 0.16 + rng_j.uniform(-0.09, 0.09, size=len(sub_v))
    ax_6a.scatter(jx, sub_v, s=5.5, color=gcol, alpha=0.30, edgecolors="none", zorder=2)

    # Center slim IQR bar + exact unclipped mean marker
    q25, q50, q75 = np.percentile(raw_vals, [25, 50, 75])
    ax_6a.plot([idx_r, idx_r], [q25, q75], color=PAL["ink"], lw=2.2, zorder=4)
    ax_6a.scatter(idx_r, mv, s=26, facecolor="white", edgecolor=PAL["ink"], lw=1.2, zorder=5)
    ax_6a.text(idx_r, 0.36 if mv >= 0 else -0.36, f"mean {mv:+.03f}", ha="center", va="center", fontsize=6.6, color=gcol)

ax_6a.set_xticks(range(len(rain_groups)))
ax_6a.set_xticklabels([g[0] for g in rain_groups], fontsize=7.2)
ax_6a.set_xlim(-0.42, 3.55)
ax_6a.set_ylim(-0.41, 0.41)
ax_6a.set_ylabel(r"Homeostatic relaxation rate $\kappa$ ($\mathrm{day}^{-1}$)")

# Panel b: Paired Slope / Point-Range Plot for Stage-II Gray-Zone Resolution (No Fat Bars)
ax_6b = fig.add_subplot(gs6[1])
panel_lbl(ax_6b, "b", x=-0.20, y=1.10)
subtle_header(ax_6b, "Day-7 gray-zone mortality split")

cn_ext_gz = cn_dyn_all[(cn_dyn_all["is_ext"] == 1) & (cn_dyn_all["opbm_prob0"] >= 0.02)]
def binom_ci(s_ser):
    n = float(len(s_ser))
    p = float(s_ser.mean())
    se = np.sqrt(p * (1.0 - p) / n)
    return p * 100, max(0, (p - 1.96 * se) * 100), min(100, (p + 1.96 * se) * 100)

rc_m, rc_l, rc_h = binom_ci(cn_ext_gz.loc[cn_ext_gz["kappa_relax"] > 0, "dead"])
dc_m, dc_l, dc_h = binom_ci(cn_ext_gz.loc[cn_ext_gz["kappa_relax"] <= 0, "dead"])
ru_m, ru_l, ru_h = binom_ci(us_dyn.loc[us_dyn["kappa_relax"] > 0, "dead"])
du_m, du_l, du_h = binom_ci(us_dyn.loc[us_dyn["kappa_relax"] <= 0, "dead"])

ax_6b.plot([0, 1], [rc_m, dc_m], color=PAL["sage"], lw=1.5, zorder=2)
ax_6b.errorbar([0, 1], [rc_m, dc_m], yerr=[[rc_m - rc_l, dc_m - dc_l], [rc_h - rc_m, dc_h - dc_m]], fmt="o", color=PAL["sage"], markersize=5.2, capsize=2.5, elinewidth=1.1, label=f"China external (n = {len(cn_ext_gz)})")
ax_6b.text(0.06, rc_m + 1.5, f"{rc_m:.1f}%", fontsize=7.2, color=PAL["sage"])
ax_6b.text(0.94, dc_m + 1.8, f"{dc_m:.1f}%", ha="right", fontsize=7.2, color=PAL["sage"])

ax_6b.plot([0, 1], [ru_m, du_m], color=PAL["burgundy"], lw=1.7, zorder=3)
ax_6b.errorbar([0, 1], [ru_m, du_m], yerr=[[ru_m - ru_l, du_m - du_l], [ru_h - ru_m, du_h - du_m]], fmt="s", color=PAL["burgundy"], markersize=5.2, capsize=2.5, elinewidth=1.2, label=f"US MIMIC-IV ICU (n = {len(us_dyn)})")
ax_6b.text(0.06, ru_m - 3.2, f"{ru_m:.1f}%", fontsize=7.2, color=PAL["burgundy"])
ax_6b.text(0.94, du_m + 1.8, f"{du_m:.1f}%", ha="right", fontsize=7.2, color=PAL["burgundy"])

ax_6b.set_xticks([0, 1])
ax_6b.set_xticklabels([r"Resolvers ($\kappa > 0$)", r"Divergers ($\kappa \leq 0$)"])
ax_6b.set_xlim(-0.28, 1.28)
ax_6b.set_ylim(0, 39)
ax_6b.set_ylabel("Subsequent mortality (%, 95% CI)")
ax_6b.legend(loc="upper left", frameon=False, fontsize=6.9)

# Panel c: Seven-Day Landmark ROC with Shaded 95% Bootstrap CI Ribbon
ax_6c = fig.add_subplot(gs6[2])
panel_lbl(ax_6c, "c", x=-0.18, y=1.10)
subtle_header(ax_6c, "7-day landmark mortality ROC")
m_u_s0 = smf.logit("dead ~ age + sofa", data=us_dyn).fit(disp=False)
m_u_s2 = smf.logit("dead ~ age + sofa + opbm_logit0 + V0 + kappa_relax", data=us_dyn).fit(disp=False)
p_u2 = np.asarray(m_u_s2.predict())
lo_6, hi_6 = bootstrap_roc_band(us_dyn["dead"].values, p_u2, fpr_g, n_boot=250)
ax_6c.fill_between(fpr_g, lo_6, hi_6, color=PAL["burgundy"], alpha=0.12)

cn_tr_d = cn_dyn_all["is_ext"] == 0
cn_te_d = cn_dyn_all["is_ext"] == 1
mc2 = smf.logit("dead ~ opbm_logit0 + V0 + kappa_relax", data=cn_dyn_all[cn_tr_d]).fit(disp=False)
p_c2 = np.asarray(mc2.predict(cn_dyn_all[cn_te_d]))

for lbl, y_r, p_r, col, ls, lw in [
    ("China ext. two-stage", cn_dyn_all.loc[cn_te_d, "dead"].values, p_c2, PAL["sage"], "-.", 1.7),
    ("US + two-stage OPBM & κ", us_dyn["dead"].values, p_u2, PAL["burgundy"], "-", 1.9),
    ("US age + complete SOFA", us_dyn["dead"].values, np.asarray(m_u_s0.predict()), PAL["slate"], "--", 1.4),
]:
    fpr, tpr, _ = roc_curve(y_r, p_r)
    ax_6c.plot(fpr, tpr, color=col, ls=ls, lw=lw, label=f"{lbl} ({roc_auc_score(y_r, p_r):.3f})")
ax_6c.plot([0, 1], [0, 1], color="#D0D5DC", ls="--", lw=0.8)
ax_6c.set_xlim(0, 1)
ax_6c.set_ylim(0, 1)
ax_6c.set_xlabel("1 − Specificity")
ax_6c.set_ylabel("Sensitivity")
ax_6c.legend(loc="lower right", frameon=False, fontsize=6.8)

save_ed_fig(fig, "Fig6_Homeostatic_Bifurcation_and_TwoStage_Resolution")
print("\nAll 6 redesigned vector figures rendered successfully")
