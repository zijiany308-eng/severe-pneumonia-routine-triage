"""Sample-level pseudobulk analysis of bronchoalveolar (GSE155249) and peripheral blood (GSE167363) scRNA-seq."""

import os
import io
import gzip
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.io import mmread
from scipy import stats
import h5py

warnings.filterwarnings("ignore")

STUDY_DIR = os.environ.get("SCAP_STUDY_DIR", os.path.dirname(os.path.abspath(__file__)))
SC_DIR = os.path.join(STUDY_DIR, "scrna_validation")
BAL_DIR = os.path.join(SC_DIR, "GSE155249_BALF")
BLD_DIR = os.path.join(SC_DIR, "GSE167363_Blood")
RES_OUT = os.path.join(STUDY_DIR, "manuscript_outputs")
os.makedirs(BAL_DIR, exist_ok=True)
os.makedirs(BLD_DIR, exist_ok=True)

HEADERS = {"User-Agent": "Wget/1.21.4"}

def download_one(url, out_path):
    if os.path.exists(out_path) and os.path.getsize(out_path) > 1024:
        return out_path
    tmp = out_path + ".part"
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(tmp, out_path)
            return out_path
        except Exception as e:
            if attempt == 3:
                raise RuntimeError(f"Failed {url}: {e}")
    return out_path

def gsm_suppl_url(gsm_id, filename):
    prefix = gsm_id[:-3] + "nnn"
    return f"https://ftp.ncbi.nlm.nih.gov/geo/samples/{prefix}/{gsm_id}/suppl/{urllib.request.quote(filename)}"

# 1. Download GSE155249 Metadata + All 19 ICU BALF 10x HDF5 Matrices (~230 MB)
print("1. Downloading GSE155249 (Nature 2021 ICU Pneumonia Alveolar BALF scRNA-seq, 105,715 cells)...")
meta_url = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE155nnn/GSE155249/suppl/GSE155249_supplement-metadata.csv.gz"
meta_path = download_one(meta_url, os.path.join(BAL_DIR, "GSE155249_supplement-metadata.csv.gz"))

fl_txt = urllib.request.urlopen(
    urllib.request.Request("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE155nnn/GSE155249/suppl/filelist.txt", headers=HEADERS),
    timeout=25
).read().decode("utf-8")
bal_files = [ln.split("\t")[1].strip() for ln in fl_txt.splitlines() if "filtered_feature_bc_matrix.h5" in ln]

tasks_dl = []
for fn in bal_files:
    gsm = fn.split("_")[0]
    tasks_dl.append((gsm_suppl_url(gsm, fn), os.path.join(BAL_DIR, fn)))

# Also queue GSE167363 Blood 10x MTX triplets (~310 MB across 12 samples)
fl_bld = urllib.request.urlopen(
    urllib.request.Request("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE167nnn/GSE167363/suppl/filelist.txt", headers=HEADERS),
    timeout=25
).read().decode("utf-8")
bld_files = [ln.split("\t")[1].strip() for ln in fl_bld.splitlines() if ln.startswith("File\tGSM")]
for fn in bld_files:
    gsm = fn.split("_")[0]
    tasks_dl.append((gsm_suppl_url(gsm, fn), os.path.join(BLD_DIR, fn)))

print(f"   Downloading {len(tasks_dl)} single-cell files in parallel (6 threads)...")
with ThreadPoolExecutor(max_workers=6) as ex:
    futs = [ex.submit(download_one, u, p) for u, p in tasks_dl]
    done_cnt = 0
    for fut in as_completed(futs):
        fut.result()
        done_cnt += 1
        if done_cnt % 15 == 0 or done_cnt == len(tasks_dl):
            print(f"     Completed {done_cnt}/{len(tasks_dl)} files")

# 2. Analyze GSE155249 Alveolar BALF Single-Cell Atlas (105,715 Annotated Cells)
print("\n2. Analyzing GSE155249 Alveolar BALF Single-Cell Atlas (N = 105,715 cells across 19 ICU samples)...")
bal_meta = pd.read_csv(meta_path, compression="gzip")
bal_meta = bal_meta.rename(columns={"Unnamed: 0": "barcode"})
# Note from README: Cell barcodes in metadata are suffixed with 0-based sample index (-0 for Sample_1, ..., -18 for Sample_19)
bal_meta = bal_meta.set_index("barcode")

# Target mechanistic gene panels
GENE_PANELS = {
    "Macrophage_Ferritin_Iron": ["FTH1", "FTL", "CD163", "HMOX1", "MERTK", "SLC40A1", "BLVRB"],
    "Homeostatic_TRAM_Signature": ["FABP4", "MARCO", "PPARG", "MRC1"],
    "IL6_STAT3_Inflammatory": ["IL6R", "IL6ST", "STAT3", "SOCS3", "BCL3", "OSM", "CEBPD", "S100A8", "S100A9", "CCL2"],
    "NR3C1_Glucocorticoid_Stress": ["NR3C1", "FKBP5", "TSC22D3", "ZBTB16", "DUSP1", "DDIT4", "IL1R2", "CXCR4"],
    "Alveolar_Homing_Chemokine_Rec": ["CXCR3", "CXCR6", "CCR5", "ITGAE"],
    "AICD_Exhaustion_Apoptosis": ["FAS", "FASLG", "CASP3", "PDCD1", "LAG3", "HAVCR2", "TIGIT"],
    "MoAM_Tcell_Recruiting_Chemokines": ["CCL2", "CCL7", "CCL8", "CXCL9", "CXCL10", "CXCL11"],
    "Azurophilic_HBP_Granule": ["AZU1", "MPO", "ELANE", "CTSG", "DEFA4", "MMP8", "LCN2"],
}
KEY_GENES = sorted({g for gl in GENE_PANELS.values() for g in gl} | {"CD3D", "CD8A", "CD4", "NKG7", "MS4A1", "CD19", "MZB1", "JCHAIN", "IGHG1", "IGHA1", "BCL2", "MCL1", "BCL2L11"})

def read_10x_h5_subset(h5_path, sample_num_1based, valid_meta_df, target_genes):
    """Memory-lean reader for 10x Genomics v3 HDF5 stripping GRCh38______ hybrid genome prefix."""
    import re
    suf = f"-{sample_num_1based - 1}"
    with h5py.File(h5_path, "r") as f:
        grp = f["matrix"]
        bcs_raw = [b.decode("utf-8").split("-")[0] + suf for b in grp["barcodes"][:]]
        gene_names = [re.sub(r"^GRCh38_+", "", g.decode("utf-8")) for g in grp["features"]["name"][:]]
        data = grp["data"][:]
        indices = grp["indices"][:]
        indptr = grp["indptr"][:]
        shape = tuple(grp["shape"][:])
        csc = sp.csc_matrix((data, indices, indptr), shape=shape)

    # Filter strictly to author-QC'd cells in supplement-metadata
    bc_ser = pd.Series(bcs_raw)
    keep_mask = bc_ser.isin(valid_meta_df.index).values
    if keep_mask.sum() == 0:
        return None
    csc_sub = csc[:, keep_mask]
    bcs_kept = bc_ser[keep_mask].values
    tot_umi = np.asarray(csc_sub.sum(axis=0)).ravel().astype(np.float32)
    scale = 1e4 / np.maximum(tot_umi, 1.0)

    # Map gene name -> row indices (sum duplicate gene symbols if any)
    g_to_idx = {}
    for idx_g, g in enumerate(gene_names):
        if g in target_genes:
            g_to_idx.setdefault(g, []).append(idx_g)

    expr_mat = np.zeros((len(bcs_kept), len(target_genes)), dtype=np.float32)
    t_list = list(target_genes)
    for j, tg in enumerate(t_list):
        r_idxs = g_to_idx.get(tg, [])
        if r_idxs:
            raw_g = np.asarray(csc_sub[r_idxs, :].sum(axis=0)).ravel()
            expr_mat[:, j] = np.log1p(raw_g * scale)

    df_e = pd.DataFrame(expr_mat, index=bcs_kept, columns=t_list)
    return df_e

bal_expr_parts = []
for fn in sorted(bal_files, key=lambda s: int(s.split("Sample_")[1].split("_")[0])):
    s_num = int(fn.split("Sample_")[1].split("_")[0])
    part = read_10x_h5_subset(os.path.join(BAL_DIR, fn), s_num, bal_meta, KEY_GENES)
    if part is not None:
        bal_expr_parts.append(part)

bal_expr = pd.concat(bal_expr_parts, axis=0)
bal_common = bal_meta.loc[bal_expr.index].copy()
print(f"   Matched exact QC'd BALF single cells: {len(bal_expr):,} / {len(bal_meta):,} (Non-COVID ICU Pneumonia = {int((~bal_common['COVID-19']).sum()):,}, Severe Viral Pneumonia = {int(bal_common['COVID-19'].sum()):,})")

# Compute module scores (mean log1p CP10K across panel genes)
for p_name, g_list in GENE_PANELS.items():
    avail = [g for g in g_list if g in bal_expr.columns]
    bal_common[p_name] = bal_expr[avail].mean(axis=1).values
for g in ["NR3C1", "FKBP5", "TSC22D3", "DDIT4", "CXCR4", "BCL2L11", "FTH1", "CD163", "HMOX1", "IL1R2", "AZU1"]:
    if g in bal_expr.columns:
        bal_common[f"g_{g}"] = bal_expr[g].values

# Collapse fine clusters into major alveolar compartments
def map_bal_broad(cl):
    if cl in ("TRAM1", "TRAM2", "Prolif. AM"):
        return "Resident Alveolar Mac (TRAM)"
    if cl.startswith("MoAM"):
        return f"Recruited {cl}"
    if "CD8" in cl:
        return "Alveolar CD8+ T"
    if "CD4" in cl or cl == "Treg":
        return "Alveolar CD4+ T"
    if cl == "iNKT cells":
        return "Alveolar iNKT"
    if cl == "B cells":
        return "Alveolar CD19+ B"
    if cl == "Plasma cells":
        return "Alveolar Plasma cells"
    if "AT2" in cl or "Ciliated" in cl or "Club" in cl or "Ionocytes" in cl:
        return "Alveolar Epithelium"
    return "Alveolar DC / Other Myeloid"

bal_common["Broad_Lineage"] = bal_common["Cluster"].map(map_bal_broad)

print("\nALVEOLAR MACROPHAGE DEVELOPMENTAL SPECTRUM (TRAM -> MoAM1..4) IN HUMAN LUNG (N=105,715) ")
mac_order = ["Resident Alveolar Mac (TRAM)", "Recruited MoAM1", "Recruited MoAM2", "Recruited MoAM3", "Recruited MoAM4"]
bal_mac_summary = []
for m_cl in mac_order:
    sub = bal_common[bal_common["Broad_Lineage"] == m_cl]
    # Sample-level pseudobulk across the 19 ICU BALF samples
    pb = sub.groupby("Sample")[["Macrophage_Ferritin_Iron", "Homeostatic_TRAM_Signature", "IL6_STAT3_Inflammatory", "NR3C1_Glucocorticoid_Stress", "g_FTH1", "g_CD163", "g_HMOX1", "g_IL1R2"]].mean()
    print(f"  {m_cl:30s} (cells={len(sub):6,}, samples={len(pb):2d}): Ferritin/Iron={pb['Macrophage_Ferritin_Iron'].mean():.3f} | TRAM_Homeo={pb['Homeostatic_TRAM_Signature'].mean():.3f} | IL6/STAT3={pb['IL6_STAT3_Inflammatory'].mean():.3f} | NR3C1_Stress={pb['NR3C1_Glucocorticoid_Stress'].mean():.3f}")
    bal_mac_summary.append({
        "Compartment": m_cl, "N_Cells": len(sub), "N_Samples": len(pb),
        "Ferritin_Iron_Score": pb["Macrophage_Ferritin_Iron"].mean(),
        "Ferritin_Iron_SEM": pb["Macrophage_Ferritin_Iron"].sem(),
        "Homeo_TRAM_Score": pb["Homeostatic_TRAM_Signature"].mean(),
        "IL6_STAT3_Score": pb["IL6_STAT3_Inflammatory"].mean(),
        "NR3C1_Stress_Score": pb["NR3C1_Glucocorticoid_Stress"].mean(),
        "FTH1_expr": pb["g_FTH1"].mean(), "CD163_expr": pb["g_CD163"].mean(), "IL1R2_expr": pb["g_IL1R2"].mean(),
    })
pd.DataFrame(bal_mac_summary).to_csv(os.path.join(RES_OUT, "sc_balf_macrophage_spectrum.tsv"), sep="\t", index=False)

# Paired sample-level pseudobulk test: Recruited MoAM (MoAM1-4) vs Resident TRAM across all 19 samples AND in Non-COVID ICU Pneumonia
pb_tram = bal_common[bal_common["Broad_Lineage"] == "Resident Alveolar Mac (TRAM)"].groupby("Sample")["Macrophage_Ferritin_Iron"].mean()
pb_moam = bal_common[bal_common["Broad_Lineage"].str.startswith("Recruited MoAM")].groupby("Sample")["Macrophage_Ferritin_Iron"].mean()
shared_s = pb_tram.index.intersection(pb_moam.index)
t_mac, p_mac = stats.ttest_rel(pb_moam.loc[shared_s], pb_tram.loc[shared_s])
noncovid_s = bal_common.loc[~bal_common["COVID-19"], "Sample"].unique()
shared_nc = [s for s in shared_s if s in noncovid_s]
print(f"  -> Paired Sample-Level Pseudobulk (MoAM vs TRAM Ferritin/CD163/HMOX1, n={len(shared_s)} ICU BALF samples): MoAM={pb_moam.loc[shared_s].mean():.3f} vs TRAM={pb_tram.loc[shared_s].mean():.3f} (paired t={t_mac:+.2f}, p={p_mac:.2e}; Non-COVID ICU samples n={len(shared_nc)}: MoAM={pb_moam.loc[shared_nc].mean():.3f} vs TRAM={pb_tram.loc[shared_nc].mean():.3f})")

print("\nWHY T/NK CELLS COLLAPSE IN BLOOD WHILE B/PLASMA ARE SPARED: LUNG EXTRAVASATION + AICD ")
lymph_order = ["Alveolar CD8+ T", "Alveolar CD4+ T", "Alveolar iNKT", "Alveolar CD19+ B", "Alveolar Plasma cells"]
bal_lymph_rows = []
for l_cl in lymph_order:
    sub = bal_common[bal_common["Broad_Lineage"] == l_cl]
    cnts = sub.groupby("Sample").size()
    valid_s = cnts[cnts >= 10].index
    pb = sub[sub["Sample"].isin(valid_s)].groupby("Sample")[["Alveolar_Homing_Chemokine_Rec", "AICD_Exhaustion_Apoptosis", "NR3C1_Glucocorticoid_Stress", "g_NR3C1", "g_TSC22D3", "g_FKBP5", "g_CXCR4"]].mean()
    print(f"  {l_cl:24s} (cells={len(sub):5,}, samples={len(pb):2d}): Lung_Homing(CXCR3/6/CCR5)={pb['Alveolar_Homing_Chemokine_Rec'].mean():.3f} | AICD/Exhaust(FAS/PD1/LAG3)={pb['AICD_Exhaustion_Apoptosis'].mean():.3f} | GR_Stress={pb['NR3C1_Glucocorticoid_Stress'].mean():.3f}")
    bal_lymph_rows.append({
        "Lineage": l_cl, "Compartment": "Alveolar BALF", "N_Cells": len(sub), "N_Samples": len(pb),
        "Lung_Homing_Mean": pb["Alveolar_Homing_Chemokine_Rec"].mean(), "Lung_Homing_SEM": pb["Alveolar_Homing_Chemokine_Rec"].sem(),
        "AICD_Exhaust_Mean": pb["AICD_Exhaustion_Apoptosis"].mean(), "AICD_Exhaust_SEM": pb["AICD_Exhaustion_Apoptosis"].sem(),
        "GR_Module_Mean": pb["NR3C1_Glucocorticoid_Stress"].mean(), "GR_Module_SEM": pb["NR3C1_Glucocorticoid_Stress"].sem(),
        "TSC22D3_Mean": pb["g_TSC22D3"].mean(), "NR3C1_Mean": pb["g_NR3C1"].mean(),
    })

pb_cd8 = bal_common[bal_common["Broad_Lineage"].isin(["Alveolar CD8+ T", "Alveolar CD4+ T"])].groupby("Sample")[["Alveolar_Homing_Chemokine_Rec", "AICD_Exhaustion_Apoptosis", "NR3C1_Glucocorticoid_Stress"]].mean()
pb_bpl = bal_common[bal_common["Broad_Lineage"].isin(["Alveolar CD19+ B", "Alveolar Plasma cells"])].groupby("Sample")[["Alveolar_Homing_Chemokine_Rec", "AICD_Exhaustion_Apoptosis", "NR3C1_Glucocorticoid_Stress"]].mean()
sh_lb = pb_cd8.index.intersection(pb_bpl.index)
t_hm, p_hm = stats.ttest_rel(pb_cd8.loc[sh_lb, "Alveolar_Homing_Chemokine_Rec"], pb_bpl.loc[sh_lb, "Alveolar_Homing_Chemokine_Rec"])
t_ai, p_ai = stats.ttest_rel(pb_cd8.loc[sh_lb, "AICD_Exhaustion_Apoptosis"], pb_bpl.loc[sh_lb, "AICD_Exhaustion_Apoptosis"])
t_gm, p_gm = stats.ttest_rel(pb_cd8.loc[sh_lb, "NR3C1_Glucocorticoid_Stress"], pb_bpl.loc[sh_lb, "NR3C1_Glucocorticoid_Stress"])
print(f"  -> Paired Sample-Level Pseudobulk (Alveolar T vs Alveolar B/Plasma across n={len(sh_lb)} ICU BALF samples):")
print(f"     Lung Homing (CXCR3/CXCR6/CCR5/CD103): Alveolar T = {pb_cd8.loc[sh_lb,'Alveolar_Homing_Chemokine_Rec'].mean():.3f} vs B/Plasma = {pb_bpl.loc[sh_lb,'Alveolar_Homing_Chemokine_Rec'].mean():.3f} (paired t={t_hm:+.2f}, p={p_hm:.2e})")
print(f"     AICD / Exhaustion (FAS/CASP3/PD1)   : Alveolar T = {pb_cd8.loc[sh_lb,'AICD_Exhaustion_Apoptosis'].mean():.3f} vs B/Plasma = {pb_bpl.loc[sh_lb,'AICD_Exhaustion_Apoptosis'].mean():.3f} (paired t={t_ai:+.2f}, p={p_ai:.2e})")
print(f"     GR Stress Module                    : Alveolar T = {pb_cd8.loc[sh_lb,'NR3C1_Glucocorticoid_Stress'].mean():.3f} vs B/Plasma = {pb_bpl.loc[sh_lb,'NR3C1_Glucocorticoid_Stress'].mean():.3f} (paired t={t_gm:+.2f}, p={p_gm:.2e})")

# Also check MoAM chemokine ligand production (CCL2/7/8, CXCL9/10/11) vs TRAM
pb_moam_ch = bal_common[bal_common["Broad_Lineage"].str.startswith("Recruited MoAM")].groupby("Sample")["MoAM_Tcell_Recruiting_Chemokines"].mean()
pb_tram_ch = bal_common[bal_common["Broad_Lineage"] == "Resident Alveolar Mac (TRAM)"].groupby("Sample")["MoAM_Tcell_Recruiting_Chemokines"].mean()
t_ch, p_ch = stats.ttest_rel(pb_moam_ch.loc[shared_s], pb_tram_ch.loc[shared_s])
print(f"  -> Recruited MoAM vs Resident TRAM T-Cell-Recruiting Chemokines (CCL2/7/8, CXCL9/10/11): MoAM = {pb_moam_ch.loc[shared_s].mean():.3f} vs TRAM = {pb_tram_ch.loc[shared_s].mean():.3f} (paired t={t_ch:+.2f}, p={p_ch:.2e})")

# 3. Analyze GSE167363 Peripheral Blood scRNA-seq (Survivors vs Non-Survivors + Healthy, 12 Samples)
print("\n3. Analyzing GSE167363 Peripheral Blood Single-Cell Cohort (Healthy vs Sepsis Survivors & Non-Survivors, T0 & T6)...")
# Group files by GSM sample prefix
gsm_groups = {}
for fn in bld_files:
    parts = fn.split("_")
    gsm = parts[0]
    gsm_groups.setdefault(gsm, {})
    if "barcodes" in fn:
        gsm_groups[gsm]["bc"] = os.path.join(BLD_DIR, fn)
        gsm_groups[gsm]["label"] = "_".join(parts[1:-1])
    elif "features" in fn:
        gsm_groups[gsm]["feat"] = os.path.join(BLD_DIR, fn)
    elif "matrix" in fn:
        gsm_groups[gsm]["mtx"] = os.path.join(BLD_DIR, fn)

# Exact sample metadata from GSE167363 series_matrix from series matrix:
# GSM5102900: HC1 (Healthy), GSM5102901: HC2 (Healthy)
# GSM5102902: NS_LS_T0 (Non-survivor 1, T0), GSM5102903: NS_LS_T6 (Non-survivor 1, T6)
# GSM5102904: S1_T0 (Survivor 1, T0 [file named P50_T0]), GSM5102905: S1_T6 (Survivor 1, T6)
# GSM5511351: NS_ES_T0 (Non-survivor 2, T0), GSM5511352: NS_ES_T6 (Non-survivor 2, T6)
# GSM5511353: S2_T0 (Survivor 2, T0), GSM5511354: S2_T6 (Survivor 2, T6)
# GSM5511355: S3_T0 (Survivor 3, T0), GSM5511356: S3_T6 (Survivor 3, T6)
SAMPLE_INFO = {
    "GSM5102900": ("HC1", "Healthy", "HC", "T0"),
    "GSM5102901": ("HC2", "Healthy", "HC", "T0"),
    "GSM5102902": ("NS1_T0", "Non-survivor", "NS1", "T0"),
    "GSM5102903": ("NS1_T6", "Non-survivor", "NS1", "T6"),
    "GSM5102904": ("S1_T0", "Survivor", "S1", "T0"),
    "GSM5102905": ("S1_T6", "Survivor", "S1", "T6"),
    "GSM5511351": ("NS2_T0", "Non-survivor", "NS2", "T0"),
    "GSM5511352": ("NS2_T6", "Non-survivor", "NS2", "T6"),
    "GSM5511353": ("S2_T0", "Survivor", "S2", "T0"),
    "GSM5511354": ("S2_T6", "Survivor", "S2", "T6"),
    "GSM5511355": ("S3_T0", "Survivor", "S3", "T0"),
    "GSM5511356": ("S3_T6", "Survivor", "S3", "T6"),
}

MARKER_GENES_BLD = sorted(set(KEY_GENES) | {
    "LYZ", "CD14", "FCGR3A", "S100A12", "HLA-DRA", "CD74",
    "CD3E", "IL7R", "CCR7", "GZMB", "PRF1", "GNLY", "KLRF1",
    "CD79A", "IGKC", "PPBP", "PF4", "HBB", "MT-CO1", "MT-ND1", "MT-CYB",
})

bld_cells_list = []
for gsm, (sname, outcome_grp, donor_id, tp) in sorted(SAMPLE_INFO.items()):
    info_g = gsm_groups[gsm]
    feats = pd.read_csv(info_g["feat"], sep="\t", header=None, compression="gzip")
    g_syms = feats[1].astype(str).values
    bcs = pd.read_csv(info_g["bc"], sep="\t", header=None, compression="gzip")[0].astype(str).values
    with gzip.open(info_g["mtx"], "rb") as fm:
        mat = mmread(fm).tocsc()  # (n_genes, n_cells)

    tot_u = np.asarray(mat.sum(axis=0)).ravel().astype(np.float32)
    n_genes_det = np.diff(mat.indptr)
    mt_idx = [i for i, g in enumerate(g_syms) if g.startswith("MT-")]
    mt_pct = (np.asarray(mat[mt_idx, :].sum(axis=0)).ravel() / np.maximum(tot_u, 1.0)) * 100.0
    hb_idx = [i for i, g in enumerate(g_syms) if g in ("HBA1", "HBA2", "HBB")]
    hb_pct = (np.asarray(mat[hb_idx, :].sum(axis=0)).ravel() / np.maximum(tot_u, 1.0)) * 100.0

    # Standard QC: >=200 genes, <=6000 genes, <=20% mito, <=10% RBC hemoglobin
    qc_ok = (n_genes_det >= 200) & (n_genes_det <= 6000) & (mt_pct <= 20.0) & (hb_pct <= 10.0)
    mat_q = mat[:, qc_ok]
    tot_q = tot_u[qc_ok]
    scale_q = 1e4 / np.maximum(tot_q, 1.0)

    g_map = {}
    for idx_g, g in enumerate(g_syms):
        if g in MARKER_GENES_BLD:
            g_map.setdefault(g, []).append(idx_g)

    sub_df = pd.DataFrame(index=[f"{sname}_{b}" for b in bcs[qc_ok]])
    sub_df["Sample"] = sname
    sub_df["Group"] = outcome_grp
    sub_df["Donor"] = donor_id
    sub_df["Timepoint"] = tp
    for tg in MARKER_GENES_BLD:
        r_i = g_map.get(tg, [])
        if r_i:
            raw_v = np.asarray(mat_q[r_i, :].sum(axis=0)).ravel()
            sub_df[tg] = np.log1p(raw_v * scale_q).astype(np.float32)
        else:
            sub_df[tg] = np.float32(0.0)
    bld_cells_list.append(sub_df)

bld_df = pd.concat(bld_cells_list, axis=0)
print(f"   Total QC'd Peripheral Blood Single Cells (GSE167363): N = {len(bld_df):,}")

# Deterministic canonical marker-based single-cell lineage gating in PBMC:
az_score = bld_df[["AZU1", "MPO", "ELANE", "DEFA4", "MMP8", "LCN2"]].mean(axis=1)
mono_score = bld_df[["LYZ", "CD14", "S100A8", "S100A9"]].mean(axis=1)
t_score = bld_df[["CD3D", "CD3E"]].mean(axis=1)
nk_score = bld_df[["NKG7", "GNLY", "KLRF1"]].mean(axis=1)
b_score = bld_df[["MS4A1", "CD79A", "CD19"]].mean(axis=1)
plasma_score = bld_df[["MZB1", "JCHAIN", "IGHG1", "IGHA1"]].mean(axis=1)
mk_score = bld_df[["PPBP", "PF4"]].mean(axis=1)

lineage_bld = np.full(len(bld_df), "Other", dtype=object)
# Assign mutually exclusive dominant lineage
scores_mat = np.vstack([mono_score, t_score, nk_score, b_score, plasma_score, mk_score]).T
dom = np.argmax(scores_mat, axis=1)
lineage_bld[dom == 0] = "CD14+/CD16+ Monocytes"
# Split T cells into CD8+ vs CD4+
is_t = (dom == 1) | ((t_score > 1.0) & (t_score >= nk_score * 0.7))
lineage_bld[is_t & (bld_df["CD8A"].values > bld_df["CD4"].values)] = "Blood CD8+ T"
lineage_bld[is_t & (bld_df["CD8A"].values <= bld_df["CD4"].values)] = "Blood CD4+ T"
lineage_bld[(dom == 2) & (~is_t)] = "Blood NK"
lineage_bld[dom == 3] = "Blood CD19+ B"
lineage_bld[(dom == 4) & (plasma_score > 1.2)] = "Blood Plasmablasts"
lineage_bld[(dom == 5) & (mk_score > 1.5)] = "Platelet / Megakaryocyte"
# Emergency granulopoiesis Low-Density Immature Pro-Neutrophils (AZU1+ MPO+ ELANE+ DEFA4+)
is_ldn = (bld_df["AZU1"].values > 0.5) & ((bld_df["MPO"].values > 0.5) | (bld_df["ELANE"].values > 0.5) | (bld_df["DEFA4"].values > 0.5)) & (~is_t)
lineage_bld[is_ldn] = "Immature Pro-Neutrophils (AZU1+ LDN)"
bld_df["Lineage"] = lineage_bld

# Compute module scores in Blood scRNA-seq
for p_name, g_list in GENE_PANELS.items():
    bld_df[p_name] = bld_df[[g for g in g_list if g in bld_df.columns]].mean(axis=1)

print("\nBlood single-cell AZU1 distribution (GSE167363) ")
lin_az = bld_df.groupby("Lineage").agg(
    N_Cells=("AZU1", "size"),
    Pct_AZU1_Pos=("AZU1", lambda s: float((s > 0).mean() * 100)),
    Mean_AZU1=("AZU1", "mean"),
    Mean_HBP_Granule_Mod=("Azurophilic_HBP_Granule", "mean"),
    Mean_NR3C1=("NR3C1", "mean"),
    Mean_GR_Stress=("NR3C1_Glucocorticoid_Stress", "mean"),
    Mean_BIM=("BCL2L11", "mean"),
).sort_values("Mean_HBP_Granule_Mod", ascending=False)
print(lin_az.to_string())
lin_az.to_csv(os.path.join(RES_OUT, "sc_blood_lineage_mechanisms.tsv"), sep="\t")

# Check LDN % and MS1 Monocyte % + Lymphocyte vs B-cell proportions across Healthy, Survivors, and Non-Survivors
samp_comp = bld_df.groupby(["Sample", "Group", "Donor", "Timepoint"])["Lineage"].value_counts(normalize=True).unstack(fill_value=0) * 100.0
print("\n  [Sample-Level Cellular Proportions (%) Across Healthy, Survivors, and Non-Survivors]:")
cols_show = [c for c in ["Immature Pro-Neutrophils (AZU1+ LDN)", "CD14+/CD16+ Monocytes", "Blood CD8+ T", "Blood CD4+ T", "Blood NK", "Blood CD19+ B", "Blood Plasmablasts"] if c in samp_comp.columns]
print(samp_comp[cols_show].round(2).to_string())
samp_comp.reset_index().to_csv(os.path.join(RES_OUT, "sc_blood_sample_proportions.tsv"), sep="\t", index=False)

# Paired Sample-Level Pseudobulk in Blood: Blood CD8+/CD4+/NK vs Blood CD19+ B for NR3C1 & GR Stress
pb_bld_t = bld_df[bld_df["Lineage"].isin(["Blood CD8+ T", "Blood CD4+ T", "Blood NK"])].groupby("Sample")[["NR3C1", "NR3C1_Glucocorticoid_Stress", "TSC22D3", "BCL2L11"]].mean()
pb_bld_b = bld_df[bld_df["Lineage"].isin(["Blood CD19+ B", "Blood Plasmablasts"])].groupby("Sample")[["NR3C1", "NR3C1_Glucocorticoid_Stress", "TSC22D3", "BCL2L11"]].mean()
sh_b = pb_bld_t.index.intersection(pb_bld_b.index)
tb_nr, pb_nr = stats.ttest_rel(pb_bld_t.loc[sh_b, "NR3C1"], pb_bld_b.loc[sh_b, "NR3C1"])
tb_gr, pb_gr = stats.ttest_rel(pb_bld_t.loc[sh_b, "NR3C1_Glucocorticoid_Stress"], pb_bld_b.loc[sh_b, "NR3C1_Glucocorticoid_Stress"])
print(f"\n  -> Paired Blood Sample-Level Pseudobulk (T/NK vs B/Plasmablast across n={len(sh_b)} samples):")
print(f"     NR3C1 Receptor: T/NK = {pb_bld_t.loc[sh_b,'NR3C1'].mean():.3f} vs B/Plasma = {pb_bld_b.loc[sh_b,'NR3C1'].mean():.3f} (paired t={tb_nr:+.2f}, p={pb_nr:.2e})")
print(f"     GR Stress Mod : T/NK = {pb_bld_t.loc[sh_b,'NR3C1_Glucocorticoid_Stress'].mean():.3f} vs B/Plasma = {pb_bld_b.loc[sh_b,'NR3C1_Glucocorticoid_Stress'].mean():.3f} (paired t={tb_gr:+.2f}, p={pb_gr:.2e})")

# Save compact summary tables for plotting
pd.DataFrame(bal_lymph_rows).to_csv(os.path.join(RES_OUT, "sc_balf_lymphoid_nr3c1.tsv"), sep="\t", index=False)

# Also compute DotPlot summary matrix across major BALF + Blood lineages for key mechanistic genes
dot_genes = ["FABP4", "MARCO", "FTH1", "CD163", "HMOX1", "CCL2", "CXCL10", "STAT3", "NR3C1", "TSC22D3", "CXCR3", "CXCR6", "FAS", "PDCD1", "AZU1", "MPO", "ELANE", "IGHG1"]
dot_rows = []
for comp_lbl, df_src, lin_col, keep_lins in [
    ("Lung BALF", bal_expr.join(bal_common[["Broad_Lineage"]]), "Broad_Lineage",
     ["Resident Alveolar Mac (TRAM)", "Recruited MoAM1", "Recruited MoAM2", "Recruited MoAM3", "Alveolar CD8+ T", "Alveolar CD4+ T", "Alveolar CD19+ B", "Alveolar Plasma cells"]),
    ("Blood PBMC", bld_df, "Lineage",
     ["Immature Pro-Neutrophils (AZU1+ LDN)", "CD14+/CD16+ Monocytes", "Blood CD8+ T", "Blood CD4+ T", "Blood NK", "Blood CD19+ B", "Blood Plasmablasts"]),
]:
    for lk in keep_lins:
        sub_l = df_src[df_src[lin_col] == lk]
        if len(sub_l) == 0:
            continue
        for dg in dot_genes:
            if dg in sub_l.columns:
                vals = sub_l[dg].values
                dot_rows.append({
                    "Compartment": comp_lbl, "Lineage": lk, "Gene": dg,
                    "Pct_Expressing": float((vals > 0).mean() * 100.0),
                    "Mean_LogExpr": float(np.mean(vals)),
                })
pd.DataFrame(dot_rows).to_csv(os.path.join(RES_OUT, "sc_dual_compartment_dotplot.tsv"), sep="\t", index=False)
print("\nSaved all single-cell mechanistic tables.")
