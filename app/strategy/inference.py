"""CPU inference engine for the 11-model ensemble, SVGP uncertainty, and 4-model base stage."""
from __future__ import annotations

import gc
import pickle
import warnings

import gpytorch
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import treelite
import treelite.gtil
import xgboost as xgb

from app.strategy.config import (
    BASE_CHECKPOINTS_DIR,
    BASE_MODEL_NAMES,
    ENSEMBLE_CHECKPOINTS_DIR,
    ENSEMBLE_MODEL_NAMES,
    extract_feature_matrix,
    load_base_config,
    load_feature_config,
    load_strategy_config,
)

DEVICE = torch.device("cpu")


class BehavioralSVGP(gpytorch.models.ApproximateGP):
    def __init__(self, inducing_points: torch.Tensor):
        variational_distribution = gpytorch.variational.CholeskyVariationalDistribution(inducing_points.size(0))
        variational_strategy = gpytorch.variational.VariationalStrategy(
            self, inducing_points, variational_distribution, learn_inducing_locations=True
        )
        super().__init__(variational_strategy)
        d = inducing_points.size(1)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = (
            gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel(ard_num_dims=d))
            + gpytorch.kernels.ScaleKernel(gpytorch.kernels.MaternKernel(nu=1.5, ard_num_dims=d))
        )

    def forward(self, x: torch.Tensor):
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class DualHeadResMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 256, dropout: float = 0.3):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden)
        self.blocks = nn.Sequential(ResBlock(hidden, dropout), ResBlock(hidden, dropout), ResBlock(hidden, dropout))
        self.norm = nn.LayerNorm(hidden)
        self.head_mu = nn.Linear(hidden, 1)
        self.head_logvar = nn.Linear(hidden, 1)
        self.head_bot = nn.Linear(hidden, 1)
        self.head_peak = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor):
        h = self.norm(self.blocks(self.in_proj(x)))
        mu = self.head_mu(h).squeeze(-1)
        logvar = self.head_logvar(h).squeeze(-1).clamp(-4.0, 4.0)
        l_bot = self.head_bot(h).squeeze(-1)
        l_peak = self.head_peak(h).squeeze(-1)
        return mu, logvar, l_bot, l_peak


class FTTransformer(nn.Module):
    def __init__(self, n_features: int, d_token: int = 48, nhead: int = 4, ff_dim: int = 128, dropout: float = 0.25):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_features, d_token) * 0.02)
        self.bias = nn.Parameter(torch.zeros(n_features, d_token))
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_token)
        self.head_mu = nn.Linear(d_token, 1)
        self.head_bot = nn.Linear(d_token, 1)
        self.head_peak = nn.Linear(d_token, 1)

    def forward(self, x: torch.Tensor):
        tok = x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        seq = torch.cat([cls, tok], dim=1)
        out = self.norm(self.encoder(seq)[:, 0, :])
        return self.head_mu(out).squeeze(-1), self.head_bot(out).squeeze(-1), self.head_peak(out).squeeze(-1)


class BehavioralGRU(nn.Module):
    def __init__(self, in_dim: int = 25, hidden: int = 64, dropout: float = 0.25):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, num_layers=2, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hidden)
        self.head_mu = nn.Linear(hidden, 1)
        self.head_bot = nn.Linear(hidden, 1)
        self.head_peak = nn.Linear(hidden, 1)

    def forward(self, x_seq: torch.Tensor):
        out, _ = self.gru(x_seq)
        h = self.norm(out[:, -1, :])
        return self.head_mu(h).squeeze(-1), self.head_bot(h).squeeze(-1), self.head_peak(h).squeeze(-1)


def gather_seq_batch(indices: np.ndarray, X_seq: np.ndarray, sym_start: np.ndarray, seq_len: int = 20) -> torch.Tensor:
    offsets = np.arange(-(seq_len - 1), 1, dtype=np.int64)[None, :]
    gather_idx = np.maximum(indices[:, None] + offsets, sym_start[indices][:, None])
    return torch.tensor(X_seq[gather_idx], dtype=torch.float32)


def zscore_tradable_cols(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Cross-sectional z-score per date strictly across tradable (is_questrade_elig) rows."""
    out = df.copy()
    q_mask = out["is_questrade_elig"].fillna(False).astype(bool)
    z_updates: dict[str, np.ndarray] = {}

    for col in cols:
        if col not in out.columns:
            z_updates[f"_z_{col}"] = np.zeros(len(out), dtype=np.float32)
            continue
        vals = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=np.float64)
        valid = q_mask.to_numpy() & np.isfinite(vals)
        q_series = pd.Series(np.where(valid, vals, np.nan), index=out.index)
        mu = q_series.groupby(out["date"]).transform("mean").to_numpy(dtype=np.float64)
        sd = q_series.groupby(out["date"]).transform("std").clip(lower=1e-6).to_numpy(dtype=np.float64)
        z = np.where(valid, (vals - mu) / sd, 0.0)
        z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        z_updates[f"_z_{col}"] = z

    return out.assign(**z_updates)


class EnsembleInferenceEngine:
    """CPU inference engine producing ensemble_score, base_score, and SVGP uncertainty."""

    def __init__(self) -> None:
        self.strategy_cfg = load_strategy_config()
        self.feature_cfg = load_feature_config()
        self.base_cfg = load_base_config()

    def score_panel(self, df_panel: pd.DataFrame, latest_only: bool = False) -> pd.DataFrame:
        sel_feats = self.feature_cfg["selected_features"]
        top25 = sel_feats[:25]
        base_feats = self.base_cfg["screened_features"]
        base_top25 = self.base_cfg["top25_features"]

        df_elig = df_panel[df_panel["is_eligible_entry"].fillna(False).astype(bool)]
        if len(df_elig) == 0:
            return df_elig.reset_index(drop=True)

        if latest_only:
            df_seq = df_elig.sort_values(["symbol", "date"]).reset_index(drop=True)
            max_dt = df_seq["date"].max()
            target_pos = np.flatnonzero((df_seq["date"] == max_dt).to_numpy())
            df_target = df_seq.iloc[target_pos].reset_index(drop=True)
        else:
            df_target = df_elig.sort_values(["date", "symbol"]).reset_index(drop=True)
            df_seq = df_target
            target_pos = None

        X_vt = extract_feature_matrix(df_target, sel_feats)
        X_vt25 = X_vt[:, :25]
        vpreds: dict[str, np.ndarray] = {}
        w_static = self.strategy_cfg["static_weights"]

        # 1. XGBoost 5-seed ensemble models
        for prefix, cls in [("xgb_ndcg", xgb.XGBRanker), ("xgb_huber", xgb.XGBRegressor), ("xgb_q80", xgb.XGBRegressor)]:
            if float(w_static.get(prefix, 0.0)) == 0.0:
                vpreds[prefix] = np.zeros(len(X_vt), dtype=np.float32)
                continue
            acc = np.zeros(len(X_vt), dtype=np.float64)
            for s_i in range(5):
                m = cls()
                m.load_model(str(ENSEMBLE_CHECKPOINTS_DIR / f"{prefix}_s{s_i}.json"))
                m.set_params(device="cpu")
                acc += m.predict(X_vt) / 5.0
                del m
            vpreds[prefix] = acc.astype(np.float32)

        # 2. Tabular / Linear / RF pickle (cpu_portable_v1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with open(ENSEMBLE_CHECKPOINTS_DIR / "tabular_linear_rf.pkl", "rb") as fp:
                tlr = pickle.load(fp)

        vpreds["lgbm_xendcg"] = (sum(m.predict(X_vt) for m in tlr["lgbm_xendcg"]) / len(tlr["lgbm_xendcg"])).astype(np.float32)
        enet_coef = np.asarray(tlr["cuml_enet_coef"], dtype=np.float64)
        enet_int = float(tlr["cuml_enet_intercept"])
        vpreds["cuml_enet"] = (X_vt.astype(np.float64) @ enet_coef + enet_int).astype(np.float32)
        vpreds["bayes_ridge"] = (
            tlr["bayes_ridge"].predict(X_vt).astype(np.float32)
            if float(w_static.get("bayes_ridge", 0.0)) != 0.0
            else np.zeros(len(X_vt), dtype=np.float32)
        )
        vpreds["pls"] = tlr["pls"].predict(X_vt).ravel().astype(np.float32)
        tl_model = treelite.Model.deserialize_bytes(tlr["cuml_rf_treelite_bytes"])
        vpreds["cuml_rf"] = treelite.gtil.predict(tl_model, X_vt).reshape(-1).astype(np.float32)
        del tlr, tl_model

        # 3. Optional deep ensemble models (ft_transformer, gru) if non-zero weight
        if float(w_static.get("ft_transformer", 0.0)) != 0.0:
            m_ft = FTTransformer(len(sel_feats), 48, 4, 128, 0.25).to(DEVICE)
            m_ft.load_state_dict(torch.load(ENSEMBLE_CHECKPOINTS_DIR / "ft_transformer.pt", map_location=DEVICE, weights_only=True))
            m_ft.eval()
            ft_v = np.empty(len(X_vt), dtype=np.float32)
            with torch.no_grad():
                for i in range(0, len(X_vt), 8192):
                    mu, _, _ = m_ft(torch.tensor(X_vt[i : i + 8192], dtype=torch.float32, device=DEVICE))
                    ft_v[i : i + 8192] = mu.numpy()
            vpreds["ft_transformer"] = ft_v
            del m_ft
        else:
            vpreds["ft_transformer"] = np.zeros(len(X_vt), dtype=np.float32)

        if float(w_static.get("gru", 0.0)) != 0.0:
            vpreds["gru"] = self._infer_gru(
                df_seq, top25, ENSEMBLE_CHECKPOINTS_DIR / "gru.pt", target_pos=target_pos, presorted=latest_only
            )
        else:
            vpreds["gru"] = np.zeros(len(X_vt), dtype=np.float32)

        # 4. SVGP predictive mean & uncertainty sigma
        ck_sv = torch.load(ENSEMBLE_CHECKPOINTS_DIR / "svgp.pt", map_location=DEVICE, weights_only=False)
        sv_m = BehavioralSVGP(ck_sv["inducing"].to(DEVICE)).to(DEVICE)
        sv_l = gpytorch.likelihoods.GaussianLikelihood().to(DEVICE)
        sv_m.load_state_dict(ck_sv["model"])
        sv_l.load_state_dict(ck_sv["likelihood"])
        sv_m.eval()
        sv_l.eval()
        sv_mu = np.empty(len(X_vt), dtype=np.float32)
        sv_sg = np.empty(len(X_vt), dtype=np.float32)
        with torch.no_grad(), gpytorch.settings.fast_pred_var(), gpytorch.settings.cholesky_jitter(1e-3):
            for i in range(0, len(X_vt), 8192):
                pr = sv_l(sv_m(torch.tensor(X_vt25[i : i + 8192], dtype=torch.float32, device=DEVICE)))
                sv_mu[i : i + 8192] = pr.mean.numpy()
                sv_sg[i : i + 8192] = pr.variance.clamp_min(1e-6).sqrt().numpy()
        vpreds["svgp_mu"] = sv_mu
        vpreds["svgp_sigma"] = sv_sg
        del sv_m, sv_l, ck_sv, X_vt, X_vt25

        # 5. Base stage 4-model predictions
        X_base = extract_feature_matrix(df_target, base_feats)
        xh2 = xgb.XGBRegressor()
        xh2.load_model(str(BASE_CHECKPOINTS_DIR / "xgb_huber.json"))
        xh2.set_params(device="cpu")
        vpreds["base_xgb_score"] = xh2.predict(X_base).astype(np.float32)
        del xh2

        m_ft2 = FTTransformer(len(base_feats), 48, 4, 128, 0.25).to(DEVICE)
        m_ft2.load_state_dict(torch.load(BASE_CHECKPOINTS_DIR / "ft_transformer.pt", map_location=DEVICE, weights_only=True))
        m_ft2.eval()
        ft2 = np.empty(len(X_base), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, len(X_base), 8192):
                mu, _, _ = m_ft2(torch.tensor(X_base[i : i + 8192], dtype=torch.float32, device=DEVICE))
                ft2[i : i + 8192] = mu.numpy()
        vpreds["base_ft_score"] = ft2
        del m_ft2

        m_mlp2 = DualHeadResMLP(len(base_feats), 256, 0.3).to(DEVICE)
        m_mlp2.load_state_dict(torch.load(BASE_CHECKPOINTS_DIR / "resmlp.pt", map_location=DEVICE, weights_only=True))
        m_mlp2.eval()
        mlp2 = np.empty(len(X_base), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, len(X_base), 8192):
                mu, _, _, _ = m_mlp2(torch.tensor(X_base[i : i + 8192], dtype=torch.float32, device=DEVICE))
                mlp2[i : i + 8192] = mu.numpy()
        vpreds["base_mlp_score"] = mlp2
        del m_mlp2, X_base

        vpreds["base_gru_score"] = self._infer_gru(
            df_seq, base_top25, BASE_CHECKPOINTS_DIR / "gru.pt", target_pos=target_pos, presorted=latest_only
        )
        gc.collect()

        # 6. Cross-sectional z-scoring & uncertainty-penalized ensemble blending
        df_scored = df_target.assign(**vpreds)
        df_scored = zscore_tradable_cols(df_scored, ENSEMBLE_MODEL_NAMES + BASE_MODEL_NAMES)

        static_score = np.zeros(len(df_scored), dtype=np.float64)
        for m in ENSEMBLE_MODEL_NAMES:
            w = float(w_static.get(m, 0.0))
            if w != 0.0:
                static_score += w * df_scored[f"_z_{m}"].to_numpy(dtype=np.float64)

        base_score = np.zeros(len(df_scored), dtype=np.float64)
        for m in BASE_MODEL_NAMES:
            base_score += 0.25 * df_scored[f"_z_{m}"].to_numpy(dtype=np.float64)

        sig = df_scored["svgp_sigma"].to_numpy(dtype=np.float64)
        med_sig = df_scored.groupby("date")["svgp_sigma"].transform("median").clip(lower=1e-6).to_numpy(dtype=np.float64)
        sig_norm = np.nan_to_num(sig / med_sig, nan=1.0, posinf=1.0, neginf=1.0)

        lam_uq = float(self.strategy_cfg["lambda_uq"])
        alpha_base = float(self.strategy_cfg["alpha_base_blend"])
        ens_score = ((1.0 - alpha_base) * static_score + alpha_base * base_score) / np.sqrt(1.0 + lam_uq * (sig_norm ** 2))

        return df_scored.assign(
            static_score=static_score.astype(np.float32),
            base_score=base_score.astype(np.float32),
            sig_norm=sig_norm.astype(np.float32),
            ensemble_score=ens_score.astype(np.float32),
        )

    @staticmethod
    def _infer_gru(
        df_inf: pd.DataFrame,
        feat_cols: list[str],
        ckpt_path,
        target_pos: np.ndarray | None = None,
        presorted: bool = False,
    ) -> np.ndarray:
        if presorted:
            df_sq = df_inf
            orig_idx = None
        else:
            df_sq = df_inf[["symbol", "date", *feat_cols]].copy()
            df_sq["_orig"] = np.arange(len(df_sq), dtype=np.int64)
            df_sq = df_sq.sort_values(["symbol", "date"]).reset_index(drop=True)
            orig_idx = df_sq["_orig"].to_numpy(dtype=np.int64)

        X_sq = extract_feature_matrix(df_sq, feat_cols)
        syms = df_sq["symbol"].to_numpy()
        s_st = np.empty(len(df_sq), dtype=np.int64)
        s_st[0] = 0
        for i in range(1, len(df_sq)):
            s_st[i] = s_st[i - 1] if syms[i] == syms[i - 1] else i

        m_gru = BehavioralGRU(len(feat_cols), 64, 0.25).to(DEVICE)
        m_gru.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
        m_gru.eval()

        eval_indices = target_pos if target_pos is not None else np.arange(len(df_sq), dtype=np.int64)
        g_v = np.empty(len(eval_indices), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, len(eval_indices), 4096):
                idx_batch = eval_indices[i : i + 4096]
                mu, _, _ = m_gru(gather_seq_batch(idx_batch, X_sq, s_st, 20).to(DEVICE))
                g_v[i : i + 4096] = mu.numpy()

        if orig_idx is None or target_pos is not None:
            return g_v
        g_out = np.empty(len(df_sq), dtype=np.float32)
        g_out[orig_idx] = g_v
        return g_out
