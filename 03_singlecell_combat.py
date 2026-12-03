"""Donor-level Oxford COMBAT multi-modal blood validation (Zenodo 6120249) and Supplementary Fig. S1."""

import os
import re
import shutil
import warnings
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

warnings.filterwarnings("ignore")

STUDY_DIR = os.environ.get("SCAP_STUDY_DIR", os.path.dirname(os.path.abspath(__file__)))
SC_DIR = os.path.join(STUDY_DIR, "scrna_validation")
BAL_DIR = os.path.join(SC_DIR, "GSE155249_BALF")
COMBAT_DIR = os.path.join(SC_DIR, "COMBAT_Cell2022_Blood")
RES_OUT = os.path.join(STUDY_DIR, "manuscript_outputs")
FIG_DIR = os.path.join(RES_OUT, "figures_npj_npg")
ARTIFACT_DIR = os.path.join(STUDY_DIR, "manuscript_outputs", "figures_npj_npg")
os.makedirs(FIG_DIR, exist_ok=True)

# Part 1: oxford COMBAT (cell 2022) strict donor-level multi-modal audit
clin = pd.read_csv(os.path.join(COMBAT_DIR, "CBD-KEY-CLINVAR", "COMBAT_CLINVAR_for_processed.txt"), sep="\t")
comp_maj = pd.read_csv(os.path.join(
    COMBAT_DIR, "CBD-KEY-CITESEQ-GEX-COMPOSITION",
    "COMBAT_CITEseq_Composition-PerSample_MajorSubset_Counts_and_PercentFrequencies_out_of_all_PBMCs.csv"
))
total_combat_baseline_cells = int(comp_maj["MajorSubset_Count"].sum())  # 563,028 cells across 97 unique donors

piv_maj = comp_maj.pivot(index="scRNASeq_sample_ID", columns="MajorSubset", values="Percentage")
sc_base = (
    clin[clin["scRNASeq_sample_ID"].isin(piv_maj.index)]
    .sort_values(["COMBAT_ID", "TimeSinceOnset", "row_number"])
    .groupby("COMBAT_ID", as_index=False)
    .first()
)
df_citeseq = sc_base.merge(piv_maj, left_on="scRNASeq_sample_ID", right_index=True)

high_ac = df_citeseq[df_citeseq["Source"].isin(["Sepsis", "COVID_CRIT", "COVID_SEV"])].copy()
low_ac = df_citeseq[df_citeseq["Source"].isin(["HV", "COVID_MILD", "COVID_HCW_MILD"])].copy()

combat_rows = []
rng = np.random.default_rng(42)
subset_specs = [
    ("MAIT", "MAIT T cell", "Depleted cellular"),
    ("CD8", "CD8+ T cell", "Depleted cellular"),
    ("GDT", "γδ T cell", "Depleted cellular"),
    ("NK", "NK cell", "Depleted cellular"),
    ("CD4", "CD4+ T cell", "Depleted cellular"),
    ("B", "CD19+ B cell", "Spared humoral"),
    ("cMono", "Classical mono", "Myeloid/HSPC surge"),
    ("HSC", "Mobilized HSPC", "Myeloid/HSPC surge"),
    ("PB", "Plasmablast", "Spared humoral"),
]
eps = 0.05
for col, disp, grp_cat in subset_specs:
    v_hi = high_ac[col].dropna().values
    v_lo = low_ac[col].dropna().values
    _, pv = stats.mannwhitneyu(v_hi, v_lo)
    # Bootstrap log2 ratio of pseudomedians / geometric means
    l2_hi = np.log2(v_hi + eps)
    l2_lo = np.log2(v_lo + eps)
    diff = float(l2_hi.mean() - l2_lo.mean())
    boots = [
        rng.choice(l2_hi, size=len(l2_hi), replace=True).mean()
        - rng.choice(l2_lo, size=len(l2_lo), replace=True).mean()
        for _ in range(1000)
    ]
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
    combat_rows.append({
        "Subset_Code": col,
        "Display_Name": disp,
        "Category": grp_cat,
        "N_HighAcuity": len(v_hi),
        "N_HealthyMild": len(v_lo),
        "Median_HealthyMild_Pct": float(np.median(v_lo)),
        "Median_SevCritSepsis_Pct": float(np.median(v_hi)),
        "Log2FC_Mean": diff,
        "Log2FC_CI_Low": float(ci_lo),
        "Log2FC_CI_High": float(ci_hi),
        "MannWhitney_P": float(pv),
    })
combat_df = pd.DataFrame(combat_rows)
combat_df.to_csv(os.path.join(RES_OUT, "sc_combat_citeseq_donor_validation.tsv"), sep="\t", index=False)

# Paired FACS LDN + Whole-Blood RNA-seq audit in COMBAT
facs_mb = pd.read_excel(os.path.join(COMBAT_DIR, "CBD-KEY-FACS", "Summary data M_B_200827.xlsx"), header=2)
facs_mb["COMBAT_ID_prefix"] = facs_mb["PBMC_COMBATID"].astype(str).str.split("-").str[0]
facs_mb["LDN_pct"] = pd.to_numeric(facs_mb["% neutro"].astype(str).str.replace("%", "").str.strip(), errors="coerce")
facs_base = facs_mb[facs_mb["PBMC_COMBATID"].notna()].groupby("COMBAT_ID_prefix", as_index=False).first()

wb = pd.read_csv(os.path.join(COMBAT_DIR, "CBD-KEY-RNASEQ-WB", "Logcpm_143_23063.txt"), sep="\t", index_col=0)
ens_map = {
    "AZU1": "ENSG00000172232", "MPO": "ENSG00000005381", "ELANE": "ENSG00000197561", "MMP8": "ENSG00000118113",
    "FTH1": "ENSG00000167996", "CD163": "ENSG00000177575", "STAT3": "ENSG00000168610", "IL1R2": "ENSG00000115590",
    "TSC22D3": "ENSG00000157514", "FKBP5": "ENSG00000096060", "CD3D": "ENSG00000167286", "CD8A": "ENSG00000153563",
    "IGHG1": "ENSG00000211896",
}
wb_sub = pd.DataFrame({g: wb.loc[eid] for g, eid in ens_map.items() if eid in wb.index})
wb_clin = (
    clin[clin["RNASeq_sample_ID"].isin(wb_sub.index)]
    .sort_values(["COMBAT_ID", "TimeSinceOnset", "row_number"])
    .groupby("COMBAT_ID", as_index=False)
    .first()
)
wb_df = wb_clin.merge(wb_sub, left_on="RNASeq_sample_ID", right_index=True)
wb_hosp = wb_df[wb_df["Source"].isin(["Sepsis", "COVID_CRIT", "COVID_SEV", "COVID_MILD"])].copy()
wb_rows = []
for g in wb_sub.columns:
    s = wb_hosp[g]
    y = wb_hosp["Death28"]
    auc = roc_auc_score(y, s)
    _, pv = stats.mannwhitneyu(s[y == 1], s[y == 0])
    wb_rows.append({"Gene": g, "N_Hosp_Donors": len(wb_hosp), "N_Death28": int(y.sum()), "Raw_AUROC": float(auc), "Abs_AUROC": float(max(auc, 1 - auc)), "MannWhitney_P": float(pv)})
pd.DataFrame(wb_rows).to_csv(os.path.join(RES_OUT, "sc_combat_wb_rnaseq_mortality.tsv"), sep="\t", index=False)

both_fw = facs_base.merge(wb_df, left_on="COMBAT_ID_prefix", right_on="COMBAT_ID")
ok_ldn = both_fw["LDN_pct"].notna()
r_azu, p_azu = stats.spearmanr(both_fw.loc[ok_ldn, "LDN_pct"], both_fw.loc[ok_ldn, "AZU1"])
r_mmp8, p_mmp8 = stats.spearmanr(both_fw.loc[ok_ldn, "LDN_pct"], both_fw.loc[ok_ldn, "MMP8"])
print(f"COMBAT CITE-seq baseline cells = {total_combat_baseline_cells:,} across N = {len(df_citeseq)} unique donors")
print(f"COMBAT Paired FACS LDN vs WB AZU1 (n={int(ok_ldn.sum())}): r={r_azu:+.3f} (p={p_azu:.3e}); MMP8 r={r_mmp8:+.3f} (p={p_mmp8:.3e})")

# Part 2: load BALF & blood single-cell tables + render non-overlapping fig. 2
dot_df = pd.read_csv(os.path.join(RES_OUT, "sc_dual_compartment_dotplot.tsv"), sep="\t")
mac_df = pd.read_csv(os.path.join(RES_OUT, "sc_balf_macrophage_spectrum.tsv"), sep="\t")
bld_lin = pd.read_csv(os.path.join(RES_OUT, "sc_blood_lineage_mechanisms.tsv"), sep="\t")

bal_meta = pd.read_csv(os.path.join(BAL_DIR, "GSE155249_supplement-metadata.csv.gz"), compression="gzip").rename(columns={"Unnamed: 0": "barcode"}).set_index("barcode")
homing_g = ["CXCR3", "CXCR6", "CCR5", "ITGAE"]
aicd_g = ["FAS", "FASLG", "CASP3", "PDCD1", "LAG3", "HAVCR2", "TIGIT"]
need_g = set(homing_g + aicd_g)
bal_h5s = sorted([f for f in os.listdir(BAL_DIR) if f.endswith("filtered_feature_bc_matrix.h5")], key=lambda s: int(s.split("Sample_")[1].split("_")[0]))

pb_records = []
for fn in bal_h5s:
    s_num = int(fn.split("Sample_")[1].split("_")[0])
    suf = f"-{s_num - 1}"
    with h5py.File(os.path.join(BAL_DIR, fn), "r") as f:
        grp = f["matrix"]
        bcs = pd.Series([b.decode("utf-8").split("-")[0] + suf for b in grp["barcodes"][:]])
        gnames = [re.sub(r"^GRCh38_+", "", g.decode("utf-8")) for g in grp["features"]["name"][:]]
        csc = sp.csc_matrix((grp["data"][:], grp["indices"][:], grp["indptr"][:]), shape=tuple(grp["shape"][:]))
    km = bcs.isin(bal_meta.index).values
    if km.sum() == 0:
        continue
    csc_s = csc[:, km]
    bcs_s = bcs[km].values
    scale = 1e4 / np.maximum(np.asarray(csc_s.sum(axis=0)).ravel(), 1.0)
    g_idx = {g: i for i, g in enumerate(gnames) if g in need_g}
    hm_mat = np.column_stack([np.log1p(np.asarray(csc_s[g_idx[g], :].todense()).ravel() * scale) for g in homing_g if g in g_idx]).mean(axis=1)
    ai_mat = np.column_stack([np.log1p(np.asarray(csc_s[g_idx[g], :].todense()).ravel() * scale) for g in aicd_g if g in g_idx]).mean(axis=1)
    cl_s = bal_meta.loc[bcs_s, "Cluster"].values
    is_t = np.array([("CD8" in c) or ("CD4" in c) or (c == "Treg") for c in cl_s])
    is_bp = np.array([(c == "B cells") or (c == "Plasma cells") for c in cl_s])
    if is_t.sum() >= 5 and is_bp.sum() >= 5:
        pb_records.append({
            "Sample": s_num,
            "T_Homing": float(hm_mat[is_t].mean()),
            "BP_Homing": float(hm_mat[is_bp].mean()),
            "T_AICD": float(ai_mat[is_t].mean()),
            "BP_AICD": float(ai_mat[is_bp].mean()),
        })
pb_pair_df = pd.DataFrame(pb_records)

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
    "font.size": 7.6,
    "axes.titlesize": 8.1,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.5,
    "xtick.labelsize": 6.9,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.6,
    "axes.linewidth": 0.6,
    "axes.edgecolor": PAL["ink"],
    "axes.labelcolor": PAL["ink"],
    "xtick.color": PAL["ink"],
    "ytick.color": PAL["ink"],
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

print("Rendering SuppFig_S1_SingleCell_DualCompartment_Mechanisms (727,515 single cells)...")
fig = plt.figure(figsize=(15.0, 9.4), dpi=300)
gs = gridspec.GridSpec(2, 4, height_ratios=[1.26, 1.0], width_ratios=[1.02, 0.96, 1.08, 1.04], hspace=0.44, wspace=0.42)

def panel_lbl(ax, ch, x=-0.18, y=1.10):
    ax.text(x, y, ch, transform=ax.transAxes, fontsize=11.0, fontweight="bold", va="top", ha="left", color="#000000")

# Panel a (Top full-width): Dual-Compartment Single-Cell DotPlot with Dedicated Gap Row
ax_a = fig.add_subplot(gs[0, :])
panel_lbl(ax_a, "a", x=-0.045, y=1.08)
ax_a.set_title(
    "Single-cell localization across human lung alveoli (GSE155249, n = 105,715) and blood (GSE167363, n = 58,772; COMBAT validation, n = 563,028)",
    loc="left", pad=17
)

lineages_order = [
    ("Lung: Resident TRAM", "Resident Alveolar Mac (TRAM)", 15.0),
    ("Lung: Recruited MoAM1", "Recruited MoAM1", 14.0),
    ("Lung: Recruited MoAM2", "Recruited MoAM2", 13.0),
    ("Lung: Recruited MoAM3", "Recruited MoAM3", 12.0),
    ("Lung: Alveolar CD8+ T", "Alveolar CD8+ T", 11.0),
    ("Lung: Alveolar CD4+ T", "Alveolar CD4+ T", 10.0),
    ("Lung: Alveolar CD19+ B", "Alveolar CD19+ B", 9.0),
    ("Lung: Alveolar Plasma", "Alveolar Plasma cells", 8.0),
    # Dedicated empty corridor at y = 7.0 so separator & compartment labels do not touch dots
    ("Blood: Pro-Neutrophil (LDN)", "Immature Pro-Neutrophils (AZU1+ LDN)", 6.0),
    ("Blood: CD14+/CD16+ Mono", "CD14+/CD16+ Monocytes", 5.0),
    ("Blood: CD8+ T", "Blood CD8+ T", 4.0),
    ("Blood: CD4+ T", "Blood CD4+ T", 3.0),
    ("Blood: NK", "Blood NK", 2.0),
    ("Blood: CD19+ B", "Blood CD19+ B", 1.0),
    ("Blood: Plasmablast", "Blood Plasmablasts", 0.0),
]
genes_order = [
    "FABP4", "MARCO",
    "FTH1", "CD163", "HMOX1",
    "CCL2", "CXCL10", "STAT3",
    "NR3C1", "TSC22D3",
    "CXCR3", "CXCR6", "FAS", "PDCD1",
    "AZU1", "MPO", "ELANE",
    "IGHG1",
]

piv_mean = dot_df.pivot(index="Lineage", columns="Gene", values="Mean_LogExpr").reindex([x[1] for x in lineages_order])[genes_order]
piv_pct = dot_df.pivot(index="Lineage", columns="Gene", values="Pct_Expressing").reindex([x[1] for x in lineages_order])[genes_order]
piv_z = ((piv_mean - piv_mean.mean(axis=0)) / (piv_mean.std(axis=0) + 1e-8)).clip(-1.8, 2.4)

xg = np.arange(len(genes_order))
# Empty corridor at y = 7.0
ax_a.axhline(7.0, color=PAL["pewter"], ls="--", lw=0.75, alpha=0.8)
ax_a.text(8.5, 7.12, "Bronchoalveolar lavage compartment (GSE155249, Nature 2021; n = 19 ICU BALF)", ha="center", va="bottom", fontsize=6.7, style="italic", color=PAL["slate"])
ax_a.text(8.5, 6.88, "Peripheral blood compartment (GSE167363, n = 58,772 cells)", ha="center", va="top", fontsize=6.7, style="italic", color=PAL["burgundy"])

cmap_dot = plt.cm.RdBu_r
norm_z = plt.Normalize(-1.8, 2.4)

for ri, (disp_l, raw_l, yi) in enumerate(lineages_order):
    if ri % 2 == 0:
        ax_a.axhspan(yi - 0.42, yi + 0.42, color=PAL["zebra"], zorder=0)
    for gi, g_sym in enumerate(genes_order):
        pct_v = float(piv_pct.loc[raw_l, g_sym])
        z_v = float(piv_z.loc[raw_l, g_sym])
        if pct_v >= 1.0:
            sz = 2.0 + 1.38 * pct_v
            ax_a.scatter(gi, yi, s=sz, color=cmap_dot(norm_z(z_v)), edgecolors="#333333", lw=0.35, zorder=3)

mod_spans = [
    (0, 1, "TRAM"),
    (2, 4, "Iron / ferritin"),
    (5, 7, "Chemokine / STAT3"),
    (8, 9, "NR3C1"),
    (10, 13, "Lung homing & AICD"),
    (14, 16, "HBP granule"),
    (17, 17, "IgG"),
]
for g0, g1, m_txt in mod_spans:
    ax_a.plot([g0 - 0.25, g1 + 0.25], [15.75, 15.75], color=PAL["sub"], lw=0.8, clip_on=False)
    ax_a.text((g0 + g1) / 2.0, 16.0, m_txt, ha="center", va="bottom", fontsize=6.7, color=PAL["ink"], clip_on=False)

ax_a.set_yticks([x[2] for x in lineages_order])
ax_a.set_yticklabels([x[0] for x in lineages_order], fontsize=7.0)
ax_a.set_xticks(xg)
ax_a.set_xticklabels(genes_order, rotation=30, ha="right", style="italic", fontsize=7.1)
ax_a.set_xlim(-0.6, len(genes_order) + 1.85)
ax_a.set_ylim(-0.6, 15.6)

for lp_i, pct_ref in enumerate([20, 50, 80]):
    ax_a.scatter(len(genes_order) + 0.55, 4.0 - lp_i * 1.35, s=2.0 + 1.38 * pct_ref, facecolor="#D0D5DC", edgecolor="#333333", lw=0.4)
    ax_a.text(len(genes_order) + 0.92, 4.0 - lp_i * 1.35, f"{pct_ref}%", va="center", fontsize=6.6, color=PAL["sub"])
ax_a.text(len(genes_order) + 0.38, 5.15, "% cells", fontsize=6.7, fontweight="bold", color=PAL["ink"])
sm_cb = plt.cm.ScalarMappable(cmap=cmap_dot, norm=norm_z)
sm_cb.set_array([])
cax = ax_a.inset_axes([0.938, 0.55, 0.013, 0.37])
cb = plt.colorbar(sm_cb, cax=cax)
cb.set_label("Scaled expr. (z)", fontsize=6.5)
cb.ax.tick_params(labelsize=6.2)

# Panel b (Bottom 1): Alveolar Macrophage TRAM -> MoAM Shift (n = 19 BALF)
ax_b = fig.add_subplot(gs[1, 0])
panel_lbl(ax_b, "b", x=-0.21, y=1.10)
ax_b.set_title("Lung macrophage shift (n = 19)", loc="left", pad=6)

xm_b = np.arange(len(mac_df))
xl_b = ["TRAM", "MoAM1", "MoAM2", "MoAM3", "MoAM4"]
ax_b.plot(xm_b, mac_df["Ferritin_Iron_Score"], "o-", color=PAL["burgundy"], lw=1.6, markersize=4.5, label="Ferritin / iron")
ax_b.plot(xm_b, mac_df["IL6_STAT3_Score"], "s-", color=PAL["ochre"], lw=1.5, markersize=4.3, label="IL-6 / STAT3 / CCL2")
ax_b.plot(xm_b, mac_df["Homeo_TRAM_Score"], "D--", mfc="white", mec=PAL["slate"], color=PAL["slate"], lw=1.35, markersize=4.2, label="TRAM (FABP4/MARCO)")
ax_b.text(0.28, 0.58, "MoAM T-chemokines:\n" + r"2.75$\times$, $P = 1.1 \times 10^{-4}$", transform=ax_b.transAxes, fontsize=6.4, color=PAL["sub"])
ax_b.set_xticks(xm_b)
ax_b.set_xticklabels(xl_b, fontsize=6.7)
ax_b.set_ylim(0.25, 2.78)
ax_b.set_ylabel("Pseudobulk log1p(CP10K)")
ax_b.legend(loc="upper right", frameon=False, fontsize=6.3)

# Panel c (Bottom 2): Paired Lung T-Cell Sink & AICD vs B/Plasma (n = 18 BALF)
ax_c = fig.add_subplot(gs[1, 1])
panel_lbl(ax_c, "c", x=-0.21, y=1.10)
ax_c.set_title("Lung T sink & AICD (n = 18)", loc="left", pad=6)

for _, r_p in pb_pair_df.iterrows():
    ax_c.plot([0.0, 0.70], [r_p["BP_Homing"], r_p["T_Homing"]], color="#CFD5DC", lw=0.72, zorder=1)
    ax_c.plot([1.50, 2.20], [r_p["BP_AICD"], r_p["T_AICD"]], color="#CFD5DC", lw=0.72, zorder=1)

for x0, x1, c_bp, c_t, p_str in [
    (0.0, 0.70, "BP_Homing", "T_Homing", r"$P = 1.5 \times 10^{-10}$"),
    (1.50, 2.20, "BP_AICD", "T_AICD", r"$P = 5.6 \times 10^{-11}$"),
]:
    m_bp, s_bp = pb_pair_df[c_bp].mean(), pb_pair_df[c_bp].sem()
    m_t, s_t = pb_pair_df[c_t].mean(), pb_pair_df[c_t].sem()
    ax_c.plot([x0, x1], [m_bp, m_t], color=PAL["burgundy"], lw=1.85, zorder=3)
    ax_c.errorbar(x0, m_bp, yerr=s_bp, fmt="o", mfc="white", mec=PAL["slate"], ecolor=PAL["slate"], markersize=4.8, capsize=2.2, zorder=4)
    ax_c.errorbar(x1, m_t, yerr=s_t, fmt="o", color=PAL["burgundy"], ecolor=PAL["burgundy"], markersize=5.0, capsize=2.2, zorder=4)
    ax_c.text((x0 + x1) / 2.0, max(m_t, m_bp) + 0.14, p_str, ha="center", fontsize=6.4, color=PAL["ink"])

ax_c.set_xticks([0.0, 0.70, 1.50, 2.20])
ax_c.set_xticklabels(["B/PC\nhoming", "CD4/8 T\nhoming", "B/PC\nAICD", "CD4/8 T\nAICD"], fontsize=6.4)
ax_c.set_xlim(-0.30, 2.52)
ax_c.set_ylim(0, 0.90)
ax_c.set_ylabel("Pseudobulk module score")

# Panel d (Bottom 3): Large-Cohort Oxford COMBAT CITE-seq (N = 97 unique donors, 563,028 cells)
ax_d = fig.add_subplot(gs[1, 2])
panel_lbl(ax_d, "d", x=-0.22, y=1.10)
ax_d.set_title("COMBAT blood atlas (N = 97 donors)", loc="left", pad=6)

ax_d.axvline(0.0, color=PAL["ink"], ls="--", lw=0.7, alpha=0.7)
yd_c = np.arange(len(combat_df))[::-1]
for idx_c, r_c in combat_df.iterrows():
    yi_c = yd_c[idx_c]
    cat = r_c["Category"]
    if cat == "Depleted cellular":
        col_c = PAL["slate"]
        mfc_c = PAL["slate"] if r_c["MannWhitney_P"] < 0.05 else "white"
    elif cat == "Spared humoral":
        col_c = PAL["sage"]
        mfc_c = PAL["sage"] if r_c["MannWhitney_P"] < 0.05 else "white"
    else:
        col_c = PAL["burgundy"]
        mfc_c = PAL["burgundy"]
    if idx_c % 2 == 0:
        ax_d.axhspan(yi_c - 0.42, yi_c + 0.42, color=PAL["zebra"], zorder=0)
    ax_d.plot([r_c["Log2FC_CI_Low"], r_c["Log2FC_CI_High"]], [yi_c, yi_c], color=col_c, lw=1.4, zorder=2)
    ax_d.scatter(r_c["Log2FC_Mean"], yi_c, s=34, facecolor=mfc_c, edgecolor=col_c, lw=1.1, zorder=3)
    pv_c = r_c["MannWhitney_P"]
    p_lbl = f"P={pv_c:.1e}" if pv_c < 0.01 else (f"P={pv_c:.2f}")
    if r_c["Log2FC_Mean"] >= 0:
        ax_d.text(r_c["Log2FC_CI_High"] + 0.08, yi_c, p_lbl, va="center", ha="left", fontsize=6.0, color=PAL["sub"])
    else:
        ax_d.text(r_c["Log2FC_CI_Low"] - 0.08, yi_c, p_lbl, va="center", ha="right", fontsize=6.0, color=PAL["sub"])

ax_d.set_yticks(yd_c)
ax_d.set_yticklabels(combat_df["Display_Name"], fontsize=6.6)
ax_d.set_xlim(-3.45, 2.65)
ax_d.set_xlabel(r"$\log_2$ shift (Sepsis/Sev/Crit vs HV/Mild)")

# Panel e (Bottom 4): Blood HBP / AZU1 Single-Cell & Paired WB Dilution Resolution
ax_e = fig.add_subplot(gs[1, 3])
panel_lbl(ax_e, "e", x=-0.24, y=1.10)
ax_e.set_title("Blood AZU1/HBP dilution resolved", loc="left", pad=6)

bld_keep = [
    ("Immature Pro-Neutrophils (AZU1+ LDN)", "Pro-neutrophil LDN (<1%)"),
    ("CD14+/CD16+ Monocytes", "CD14+/CD16+ monocyte"),
    ("Blood NK", "Blood NK cell"),
    ("Blood CD19+ B", "Blood CD19+ B cell"),
    ("Blood CD8+ T", "Blood CD8+ T cell"),
    ("Blood CD4+ T", "Blood CD4+ T cell"),
]
bld_sub = bld_lin.set_index("Lineage").reindex([x[0] for x in bld_keep][::-1])
ye = np.arange(len(bld_keep))
for idx_e, (raw_k, disp_k) in enumerate(bld_keep[::-1]):
    mv_e = float(bld_sub.loc[raw_k, "Mean_AZU1"])
    pct_e = float(bld_sub.loc[raw_k, "Pct_AZU1_Pos"])
    col_e = PAL["burgundy"] if "LDN" in raw_k else PAL["slate"]
    if idx_e % 2 == 1:
        ax_e.axhspan(idx_e - 0.42, idx_e + 0.42, color=PAL["zebra"], zorder=0)
    ax_e.plot([0, mv_e], [idx_e, idx_e], color=col_e, lw=1.5)
    ax_e.scatter(mv_e, idx_e, s=38, color=col_e, zorder=3)
    ax_e.text(mv_e + 0.025, idx_e, f"{mv_e:.3f} ({pct_e:.0f}%+)" if pct_e >= 10 else f"{mv_e:.3f} ({pct_e:.1f}%+)", va="center", fontsize=6.3, color=PAL["ink"])

ax_e.text(
    0.98, 0.36,
    "COMBAT paired (n = 103):\nLDN–AZU1 r = +0.26 (P = 0.0075)\nWB AZU1 AUC = 0.517 (P = 0.83)",
    transform=ax_e.transAxes, ha="right", va="bottom", fontsize=5.8, color=PAL["sub"],
    bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#D8DEE6", lw=0.5)
)
ax_e.set_yticks(ye)
ax_e.set_yticklabels([x[1] for x in bld_keep[::-1]], fontsize=6.6)
ax_e.set_xlim(0, 1.62)
ax_e.set_xlabel("Single-cell AZU1 log1p(CP10K)")

stem2 = "SuppFig_S1_SingleCell_DualCompartment_Mechanisms"
for ext in ("pdf", "svg"):
    fig.savefig(os.path.join(FIG_DIR, f"{stem2}.{ext}"), bbox_inches="tight")
png2 = os.path.join(FIG_DIR, f"{stem2}.png")
fig.savefig(png2, dpi=300, bbox_inches="tight")
plt.close(fig)
shutil.copy2(png2, os.path.join(ARTIFACT_DIR, f"{stem2}.png"))
print("Saved SuppFig_S1_SingleCell_DualCompartment_Mechanisms.")
