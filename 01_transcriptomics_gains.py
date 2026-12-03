"""Perturbation RNA-seq (GSE112101, GSE85243) and UK GAinS ICU pneumonia transcriptomic analysis (E-MTAB-4421)."""

import gzip
import os
import warnings
import requests
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

STUDY_DIR = os.environ.get("SCAP_STUDY_DIR", os.path.dirname(os.path.abspath(__file__)))
EXT_DIR = os.path.join(STUDY_DIR, "external_omics_gains")
RES_OUT = os.path.join(STUDY_DIR, "manuscript_outputs")
os.makedirs(EXT_DIR, exist_ok=True)
os.makedirs(RES_OUT, exist_ok=True)

GPL_PATH = os.path.join(STUDY_DIR, "external_omics_gains", "GPL10558.annot.gz")
BASIS_PATH = os.path.join(STUDY_DIR, "external_omics_gains", "frozen_empirical_write_basis.tsv")

base_url = "https://ftp.ebi.ac.uk/biostudies/fire/E-MTAB-/421/E-MTAB-4421/Files/"
for fn in ["E-MTAB-4421.sdrf.txt", "Davenport_sepsis_Jan2016_normalised_265.txt"]:
    fp = os.path.join(EXT_DIR, fn)
    if not os.path.exists(fp):
        print(f"Downloading {fn} from EBI BioStudies...")
        with requests.get(base_url + fn, stream=True, timeout=180) as r:
            r.raise_for_status()
            with open(fp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    f.write(chunk)
    print(f"Ready: {fn} ({os.path.getsize(fp)} bytes)")

sdrf = pd.read_csv(os.path.join(EXT_DIR, "E-MTAB-4421.sdrf.txt"), sep="\t")
print("GAinS E-MTAB-4421 SDRF shape:", sdrf.shape)
print("SDRF columns:", [c for c in sdrf.columns if "Characteristics" in c or "Source" in c or "Assay" in c or "Factor" in c])
print(sdrf.iloc[:2].T.dropna())

# Parse GPL10558 probe -> Gene Symbol
probe_to_sym = {}
in_table, headers, sym_idx = False, None, None
with gzip.open(GPL_PATH, "rt", encoding="utf-8", errors="replace") as f:
    for line in f:
        if line.startswith("!platform_table_begin"):
            in_table = True; continue
        if line.startswith("!platform_table_end"):
            break
        if not in_table: continue
        parts = line.rstrip("\r\n").split("\t")
        if headers is None:
            headers = parts
            sym_idx = [i for i, h in enumerate(headers) if h.lower() == "gene symbol"][0]
            continue
        if len(parts) > sym_idx:
            sym = parts[sym_idx].split("///")[0].strip().upper()
            if sym and sym != "---":
                probe_to_sym[parts[0].strip()] = sym

with open(os.path.join(EXT_DIR, "Davenport_sepsis_Jan2016_normalised_265.txt"), "r") as f:
    for i in range(3):
        print(f"Expr line {i}:", f.readline()[:180])

expr = pd.read_csv(os.path.join(EXT_DIR, "Davenport_sepsis_Jan2016_normalised_265.txt"), sep="\t", index_col=0)
print("Raw GAinS expression matrix shape:", expr.shape)
expr["Symbol"] = expr.index.astype(str).map(probe_to_sym)
expr = expr.dropna(subset=["Symbol"])
expr["_mean"] = expr.drop(columns=["Symbol"]).mean(axis=1)
expr = expr.sort_values("_mean", ascending=False).drop_duplicates(subset=["Symbol"]).set_index("Symbol").drop(columns=["_mean"])
Z = expr.sub(expr.mean(axis=1), axis=0).div(expr.std(axis=1) + 1e-8, axis=0)
print("Gene-level GAinS matrix shape:", Z.shape)

# Define Transcriptomic Homologs of our 5 Hospital Immunological/Endocrine Axes
axes_genes = {
    "Tx_Lymphoid_CD4_CD8_NK": ["CD3D", "CD3E", "CD4", "CD8A", "CD8B", "ZAP70", "LEF1", "TCF7", "KLRB1", "NKG7", "PRF1"],
    "Tx_IL6_STAT3_Signaling": ["IL6R", "IL6ST", "STAT3", "SOCS3", "BCL3", "OSM", "CEBPD", "S100A8", "S100A9"],
    "Tx_Cortisol_NR3C1_Stress": ["FKBP5", "ZBTB16", "TSC22D3", "DUSP1", "IL1R2", "OLAH", "SAP30", "CD163"],
    "Tx_Macrophage_Iron_Ferritin": ["FTH1", "FTL", "HMOX1", "CD163", "MERTK", "SLC40A1", "BLVRB"],
    "Tx_Neutrophil_HBP_Degran": ["AZU1", "MPO", "ELANE", "CTSG", "MMP8", "OLFM4", "CEACAM8", "LCN2", "BPI"],
}

tx_scores = pd.DataFrame(index=Z.columns)
for ax_name, glist in axes_genes.items():
    valid_g = [g for g in glist if g in Z.index]
    print(f"  {ax_name:30s}: {len(valid_g)}/{len(glist)} genes matched -> {valid_g}")
    s = Z.loc[valid_g].mean(axis=0)
    tx_scores[ax_name] = (s - s.mean()) / s.std()

# Also add empirical Write_Truncation from frozen basis
basis = pd.read_csv(BASIS_PATH, sep="\t", index_col=0)
common_b = sorted(set(basis.index) & set(Z.index))
b_sub = basis.loc[common_b]
lps_gate = (b_sub["W_LPS_Mono_4h"] > 1.0) & (b_sub["W_LPS_Naive_Restim"] > 1.5)
w_sil = np.maximum(0.0, b_sub["W_LPS_Naive_Restim"] - b_sub["W_LPS_Tol_Restim"]).where(lps_gate, 0.0)
w_sil[w_sil < 1.5] = 0.0; w_sil /= np.linalg.norm(w_sil)
w_con = np.minimum(b_sub["W_LPS_Naive_Restim"], np.maximum(0.0, b_sub["W_LPS_Tol_Restim"])).where(lps_gate & ((b_sub["W_LPS_Naive_Restim"] - b_sub["W_LPS_Tol_Restim"]) < 1.5), 0.0)
w_con[w_con < 1.5] = 0.0; w_con /= np.linalg.norm(w_con)
a_sil = Z.loc[common_b].T.values @ w_sil.values
a_con = Z.loc[common_b].T.values @ w_con.values
tx_scores["Tx_Write_Truncation"] = ((a_con - a_sil) - (a_con - a_sil).mean()) / (a_con - a_sil).std()

print("\nPairwise Correlations Among the 5 Transcriptomic Host Axes in GAinS Severe CAP (N=265):")
print(tx_scores.corr().round(3))

tx_scores.to_csv(os.path.join(RES_OUT, "gains_emtab4421_tx_scores.tsv"), sep="\t")
sdrf.to_csv(os.path.join(RES_OUT, "gains_emtab4421_sdrf_clean.tsv"), sep="\t", index=False)
