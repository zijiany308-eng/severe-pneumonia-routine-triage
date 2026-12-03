"""Statistical estimators for MAR-PPI++, orthogonalized privileged bottlenecks (OPBM), and conformal risk control."""

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.preprocessing import RobustScaler, SplineTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

def bootstrap_metrics_ci(y_true, y_score, n_boot=1000, seed=42):
    """Stratified/paired nonparametric bootstrap 95% CIs for AUROC and AUPRC."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs, prcs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        s = y_true[idx].sum()
        if 0 < s < n:
            aucs.append(roc_auc_score(y_true[idx], y_score[idx]))
            prcs.append(average_precision_score(y_true[idx], y_score[idx]))
    return (
        float(roc_auc_score(y_true, y_score)),
        tuple(np.percentile(aucs, [2.5, 97.5])),
        float(average_precision_score(y_true, y_score)),
        tuple(np.percentile(prcs, [2.5, 97.5])),
    )

def compute_vif_table(df_features):
    """Compute exact Variance Inflation Factors (VIF) to audit collinearity."""
    X = sm.add_constant(np.asarray(df_features, dtype=float))
    vifs = []
    for j in range(1, X.shape[1]):
        y_j = X[:, j]
        X_oth = np.delete(X, j, axis=1)
        beta = np.linalg.lstsq(X_oth, y_j, rcond=None)[0]
        r2 = 1.0 - np.var(y_j - X_oth @ beta) / (np.var(y_j) + 1e-12)
        vifs.append({"Axis": df_features.columns[j - 1], "R2_with_others": float(r2), "VIF": float(1.0 / max(1.0 - r2, 1e-6))})
    return pd.DataFrame(vifs)

def decision_curve_net_benefit(y_true, y_prob, thresholds):
    """Vickers & Elkin (Med Decis Making 2006) clinical net benefit across risk thresholds."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    n = float(len(y_true))
    prev = float(y_true.mean())
    nb_model, nb_all = [], []
    for pt in thresholds:
        w = pt / max(1.0 - pt, 1e-6)
        pred_pos = y_prob >= pt
        tp = np.sum((pred_pos == 1) & (y_true == 1)) / n
        fp = np.sum((pred_pos == 1) & (y_true == 0)) / n
        nb_model.append(float(tp - w * fp))
        nb_all.append(float(prev - w * (1.0 - prev)))
    return np.array(nb_model), np.array(nb_all)

class DiscoveryPreprocessor:
    """Median imputer and interquartile scaler fitted on the Discovery split."""

    def __init__(self):
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = RobustScaler()
        self.columns_ = None

    def fit(self, X_disc: pd.DataFrame):
        self.columns_ = list(X_disc.columns)
        arr = self.imputer.fit_transform(X_disc)
        self.scaler.fit(arr)
        return self

    def transform(self, X_df: pd.DataFrame) -> pd.DataFrame:
        arr = self.scaler.transform(self.imputer.transform(X_df[self.columns_]))
        return pd.DataFrame(arr, index=X_df.index, columns=self.columns_)

class PrivilegedAxisEncoderBank:
    """
    Privileged biological encoder bank trained only on Discovery observed subsets.
    Provides both 6-assay coordinates and VIF-purified 5-axis macro-immunological coordinates:
      1. Z_IL6      (IL-6 / STAT3 systemic inflammation)
      2. Z_Ferritin (Macrophage iron-sequestration stress)
      3. Z_Cortisol (HPA / NR3C1 neuroendocrine stress)
      4. Z_HBP      (Neutrophil AZU1 granule release)
      5. Z_Tcell    (Pan-T CD4+/CD8+ lymphoid preservation, resolving routine-CBC CD4/CD8 collinearity)
    """

    def __init__(self, weighting="sipow", random_state=42):
        assert weighting in ("sipow", "unweighted")
        self.weighting = weighting
        self.random_state = random_state
        self.encoders_ = {}
        self.norm_stats_ = {}
        self.ordering_aucs_ = {}

    def fit(self, X_disc_std: pd.DataFrame, gt_disc_dict: dict):
        for ax_name, y_ser in gt_disc_dict.items():
            R_obs = y_ser.notna().astype(int)
            prop_clf = LogisticRegression(C=0.5, max_iter=500, random_state=self.random_state)
            prop_clf.fit(X_disc_std, R_obs)
            pi_all = np.clip(prop_clf.predict_proba(X_disc_std)[:, 1], 0.05, 0.95)
            self.ordering_aucs_[ax_name] = float(roc_auc_score(R_obs, pi_all))

            obs_mask = R_obs == 1
            enc = HistGradientBoostingRegressor(
                max_iter=120, max_depth=3, learning_rate=0.05,
                min_samples_leaf=20, l2_regularization=10.0, random_state=self.random_state
            )
            if self.weighting == "sipow":
                p_marg = float(R_obs.mean())
                w_obs = np.clip(p_marg / pi_all[obs_mask], 0.25, 4.0)
                enc.fit(X_disc_std.loc[obs_mask], y_ser.loc[obs_mask], sample_weight=w_obs)
            else:
                enc.fit(X_disc_std.loc[obs_mask], y_ser.loc[obs_mask])

            pred_disc = enc.predict(X_disc_std)
            self.encoders_[ax_name] = enc
            self.norm_stats_[ax_name] = (float(np.mean(pred_disc)), float(np.std(pred_disc) + 1e-12))

        # Also store Discovery standardization for consolidated Z_Tcell = 0.5 * (Z_CD4 + Z_CD8)
        z6_disc = self.transform_6axis(X_disc_std)
        t_raw = 0.5 * (z6_disc["Z_CD4"].values + z6_disc["Z_CD8"].values)
        self.tcell_stats_ = (float(np.mean(t_raw)), float(np.std(t_raw) + 1e-12))
        return self

    def transform_6axis(self, X_std: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X_std.index)
        for ax_name, enc in self.encoders_.items():
            mu, sd = self.norm_stats_[ax_name]
            out[ax_name] = (enc.predict(X_std) - mu) / sd
        return out

    def transform_5axis(self, X_std: pd.DataFrame) -> pd.DataFrame:
        z6 = self.transform_6axis(X_std)
        t_mu, t_sd = self.tcell_stats_
        out = pd.DataFrame({
            "Z_IL6": z6["Z_IL6"],
            "Z_Ferritin": z6["Z_Ferritin"],
            "Z_Cortisol": z6["Z_Cortisol"],
            "Z_HBP": z6["Z_HBP"],
            "Z_Tcell": (0.5 * (z6["Z_CD4"] + z6["Z_CD8"]) - t_mu) / t_sd,
        }, index=X_std.index)
        return out

class LinearOPBM(BaseEstimator):
    """
    Orthogonalized Privileged Bottleneck Model (Linear-OPBM).
    Guarantees exact L2 orthogonality Cov_disc(Z, R_perp) = 0 to prevent concept leakage.
    """

    def __init__(self, random_state=42):
        self.random_state = random_state

    def fit(self, Z_disc: pd.DataFrame, X_disc: pd.DataFrame, y_disc: np.ndarray):
        Zv = np.asarray(Z_disc, dtype=float)
        Xv = np.asarray(X_disc, dtype=float)
        yv = np.asarray(y_disc, dtype=int)

        Z_aug = sm.add_constant(Zv, has_constant="add")
        self.Gamma_ = np.linalg.lstsq(Z_aug, Xv, rcond=None)[0]
        R_perp = Xv - Z_aug @ self.Gamma_

        # Assert exact numerical orthogonality on Discovery
        max_corr = np.abs(np.corrcoef(Zv.T, R_perp.T)[:Zv.shape[1], Zv.shape[1]:]).max()
        assert max_corr < 1e-11, f"Orthogonality violation: {max_corr}"
        self.max_orth_corr_ = float(max_corr)

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        best_auc, best_r, best_C = -1.0, 0.35, 0.2
        for r_sc in [0.0, 0.10, 0.20, 0.35, 0.50, 0.60]:
            Xs = Zv if r_sc == 0.0 else np.hstack([Zv, r_sc * R_perp])
            for C_v in [0.05, 0.2, 1.0]:
                aucs = [
                    roc_auc_score(yv[va], LogisticRegression(C=C_v, max_iter=500).fit(Xs[tr], yv[tr]).predict_proba(Xs[va])[:, 1])
                    for tr, va in skf.split(Xs, yv)
                ]
                if np.mean(aucs) > best_auc:
                    best_auc, best_r, best_C = float(np.mean(aucs)), r_sc, C_v

        self.r_scale_ = best_r
        self.C_ = best_C
        Xf = Zv if best_r == 0.0 else np.hstack([Zv, best_r * R_perp])
        self.clf_ = LogisticRegression(C=best_C, max_iter=500).fit(Xf, yv)
        self.pure_clf_ = LogisticRegression(C=best_C, max_iter=500).fit(Zv, yv)
        self.attribution_corr_ = float(stats.pearsonr(self.pure_clf_.coef_[0], self.clf_.coef_[0][:Zv.shape[1]])[0])
        return self

    def decision_function(self, Z_df: pd.DataFrame, X_df: pd.DataFrame) -> np.ndarray:
        Zv = np.asarray(Z_df, dtype=float)
        Xv = np.asarray(X_df, dtype=float)
        Z_aug = sm.add_constant(Zv, has_constant="add")
        R_perp = Xv - Z_aug @ self.Gamma_
        Xs = Zv if self.r_scale_ == 0.0 else np.hstack([Zv, self.r_scale_ * R_perp])
        return self.clf_.decision_function(Xs)

    def predict_proba(self, Z_df: pd.DataFrame, X_df: pd.DataFrame) -> np.ndarray:
        lo = self.decision_function(Z_df, X_df)
        return 1.0 / (1.0 + np.exp(-lo))

class FunctionalANOVAPurifiedOPBM(BaseEstimator):
    """
    fANOVA-Purified Non-Linear Orthogonalized Privileged Bottleneck Model (fANOVA-OPBM)
    with Leave-One-Year-Out (LOYO) Temporal-Anchor Maximin tuning.
    """

    def __init__(self, random_state=42):
        self.random_state = random_state

    def fit(self, Z_disc: pd.DataFrame, X_disc: pd.DataFrame, y_disc: np.ndarray, years_disc: np.ndarray):
        Zv = np.asarray(Z_disc, dtype=float)
        Xv = np.asarray(X_disc, dtype=float)
        yv = np.asarray(y_disc, dtype=int)
        yrv = np.asarray(years_disc)

        unique_yrs = [yr for yr in sorted(np.unique(yrv)) if 5 <= yv[yrv == yr].sum() <= (yrv == yr).sum() - 5]
        best_obj, best_rho = -1e9, 0.50
        for rho in [0.0, 0.15, 0.30, 0.50, 0.75, 1.0]:
            yr_aucs = []
            for hold_yr in unique_yrs:
                ftr, fva = yrv != hold_yr, yrv == hold_yr
                sp = make_pipeline(SplineTransformer(n_knots=4, degree=2, include_bias=False), LogisticRegression(C=0.3, max_iter=500))
                sp.fit(Zv[ftr], yv[ftr])
                pz_tr = np.clip(sp.predict_proba(Zv[ftr])[:, 1], 1e-4, 1 - 1e-4)
                pz_va = np.clip(sp.predict_proba(Zv[fva])[:, 1], 1e-4, 1 - 1e-4)
                lz_va = np.log(pz_va / (1.0 - pz_va))
                if rho == 0.0:
                    tot_va = lz_va
                else:
                    grad = np.clip((yv[ftr] - pz_tr) / np.maximum(pz_tr * (1.0 - pz_tr), 0.04), -4.0, 4.0)
                    hg = HistGradientBoostingRegressor(
                        max_iter=80, max_depth=3, learning_rate=0.05, min_samples_leaf=30,
                        l2_regularization=15.0, random_state=self.random_state
                    ).fit(Xv[ftr], grad)
                    tot_va = lz_va + rho * hg.predict(Xv[fva])
                yr_aucs.append(roc_auc_score(yv[fva], 1.0 / (1.0 + np.exp(-tot_va))))
            maximin_obj = float(np.mean(yr_aucs) - 0.5 * np.std(yr_aucs))
            if maximin_obj > best_obj:
                best_obj, best_rho = maximin_obj, rho

        self.rho_ = best_rho
        self.spline_backbone_ = make_pipeline(
            SplineTransformer(n_knots=4, degree=2, include_bias=False),
            LogisticRegression(C=0.3, max_iter=500)
        ).fit(Zv, yv)
        pz_f = np.clip(self.spline_backbone_.predict_proba(Zv)[:, 1], 1e-4, 1 - 1e-4)
        lz_f = np.log(pz_f / (1.0 - pz_f))
        grad_f = np.clip((yv - pz_f) / np.maximum(pz_f * (1.0 - pz_f), 0.04), -4.0, 4.0)

        self.res_booster_ = HistGradientBoostingRegressor(
            max_iter=80, max_depth=3, learning_rate=0.05, min_samples_leaf=30,
            l2_regularization=15.0, random_state=self.random_state
        ).fit(Xv, grad_f)
        h_pred = self.res_booster_.predict(Xv)

        self.purifier_ = HistGradientBoostingRegressor(
            max_iter=80, max_depth=3, learning_rate=0.05, min_samples_leaf=25,
            l2_regularization=5.0, random_state=self.random_state
        ).fit(Zv, h_pred)

        g_orth = best_rho * (h_pred - self.purifier_.predict(Zv))
        leak_probe = HistGradientBoostingRegressor(max_iter=50, max_depth=3, random_state=self.random_state).fit(Zv, g_orth)
        self.nonlin_leak_ratio_ = float(np.var(leak_probe.predict(Zv)) / (np.var(lz_f + best_rho * h_pred) + 1e-8))
        return self

    def decompose_logits(self, Z_df: pd.DataFrame, X_df: pd.DataFrame):
        Zv = np.asarray(Z_df, dtype=float)
        Xv = np.asarray(X_df, dtype=float)
        pz = np.clip(self.spline_backbone_.predict_proba(Zv)[:, 1], 1e-4, 1 - 1e-4)
        lz = np.log(pz / (1.0 - pz))
        mz = self.purifier_.predict(Zv)
        hx = self.res_booster_.predict(Xv)
        f_bio = lz + self.rho_ * mz
        g_orth = self.rho_ * (hx - mz)
        return f_bio, g_orth, f_bio + g_orth

    def decision_function(self, Z_df: pd.DataFrame, X_df: pd.DataFrame) -> np.ndarray:
        return self.decompose_logits(Z_df, X_df)[2]

    def predict_proba(self, Z_df: pd.DataFrame, X_df: pd.DataFrame) -> np.ndarray:
        lo = self.decision_function(Z_df, X_df)
        return 1.0 / (1.0 + np.exp(-lo))

def online_mondrian_aci_delayed_feedback(
    scores: np.ndarray,
    y_true: np.ndarray,
    admit_ts: np.ndarray,
    disch_ts: np.ndarray,
    init_threshold: float,
    alpha: float = 0.08,
    step_eta: float = 0.35,
):
    """
    Delayed-feedback online Mondrian adaptive conformal threshold update (Gibbs & Candes, JMLR 2024).
    Updates theta_t = logit(tau_t) using prior non-survivors whose discharge preceded admit_ts[t]:
        theta <- theta - eta * (I{score[s] < tau} - alpha)
    """
    n = len(scores)
    order = np.argsort(admit_ts)
    s_ord = scores[order]
    y_ord = y_true[order]
    adm_ord = admit_ts[order]
    dis_ord = disch_ts[order]

    # Pre-collect all non-survivor feedback events sorted by their actual discharge/death timestamp
    pos_indices = np.where(y_ord == 1)[0]
    pos_dis_times = dis_ord[pos_indices]
    fb_sort = np.argsort(pos_dis_times)
    fb_idx_sorted = pos_indices[fb_sort]
    fb_time_sorted = pos_dis_times[fb_sort]

    theta = float(np.log(np.clip(init_threshold, 1e-5, 1 - 1e-5) / (1.0 - np.clip(init_threshold, 1e-5, 1 - 1e-5))))
    tau_history = np.zeros(n)
    rule_out_decisions = np.zeros(n, dtype=bool)
    decision_tau_at_admit = np.zeros(n)

    fb_ptr = 0
    n_fb_total = len(fb_idx_sorted)

    for t in range(n):
        cur_time = adm_ord[t]
        # Process all deaths that have completed by cur_time
        while fb_ptr < n_fb_total and fb_time_sorted[fb_ptr] <= cur_time:
            s_idx = fb_idx_sorted[fb_ptr]
            # Strict causality check: s_idx must have been admitted earlier and already assigned a triage decision
            if s_idx < t:
                missed = 1.0 if (s_ord[s_idx] < decision_tau_at_admit[s_idx]) else 0.0
                # Decaying / constant Robbins-Monro step in logit threshold space
                theta = float(np.clip(theta - step_eta * (missed - alpha), -7.5, 2.0))
            fb_ptr += 1

        tau_t = float(1.0 / (1.0 + np.exp(-theta)))
        tau_history[t] = tau_t
        decision_tau_at_admit[t] = tau_t
        rule_out_decisions[t] = (s_ord[t] < tau_t)

    # Map back to original DataFrame order and also return chronological trajectory
    inv_order = np.empty(n, dtype=int)
    inv_order[order] = np.arange(n)
    return {
        "rule_out_orig_order": rule_out_decisions[inv_order],
        "tau_chronological": tau_history,
        "y_chronological": y_ord,
        "rule_out_chronological": rule_out_decisions,
        "admit_chronological": adm_ord,
        "emp_fnr_overall": float((rule_out_decisions[y_ord == 1]).mean()),
        "emp_fnr_post_warmup50": float((rule_out_decisions[y_ord == 1][50:]).mean()) if (y_ord == 1).sum() > 50 else np.nan,
        "rule_out_pct": float(rule_out_decisions.mean() * 100.0),
        "npv": float(1.0 - y_ord[rule_out_decisions].mean()) if rule_out_decisions.sum() > 0 else np.nan,
    }

def compute_homeostatic_lyapunov(alc0, neut0, plt0, alc_t, neut_t, plt_t, delta_days, eps=0.02):
    """
    Healthy adult physiological equilibrium attractors (fixed a priori across all cohorts):
      L* = 1.8 x10^9/L, N* = 3.5 x10^9/L, P* = 220 x10^9/L.
    Returns (V0, Vt, kappa_relax).
    """
    def _energy(a, n, p):
        return (
            (np.log10(np.maximum(a, 0.05) / 1.8)) ** 2
            + (np.log10(np.maximum(n, 0.10) / 3.5)) ** 2
            + (np.log10(np.maximum(p, 5.00) / 220.0)) ** 2
        )

    v0 = _energy(alc0, neut0, plt0)
    vt = _energy(alc_t, neut_t, plt_t)
    kappa = -np.log((vt + eps) / (v0 + eps)) / float(delta_days)
    return v0, vt, kappa
