"""As-of price panel, title embeddings and the two learned predictors (M3 kNN, M4 inductive low-rank).

Every price comes from ``forecaster.world.View`` as of the task's date:

* One **date panel** per as-of date t. Its View hides the union U_t of every same-date task's target and hidden set,
  so it is stricter than each task's own View (any read it allows, every task's View allows too). Rows are the markets
  the index lists as open at t (a candidate filter only) that have a price at t through that View. Columns are the
  daily times t - (W-1) days, ..., t; every read asserts s <= t before calling ``View.price``.
* Per task, the markets in U_t that this task's own View does show (other same-date tasks' targets/siblings) are added
  as **extra rows**, read through ``task.view(world)``.
* The target is never a row: masked mode hides it at every date (world.py View.price). ``LeakError`` is never caught.

Methods (all predict the target's logit at the as-of column, used for the price at as_of + 7 d):
* M3: kNN in title-embedding space over the task's rows (date panel + extras), as-of prices averaged.
* M4: SoftImpute on the column-centred logit panel; each row i has a latent vector z_i (= U_i * d, Z = U diag(d) V^T).
  The target's z comes from a ridge map features -> z fitted on the task's rows; prediction c_t + z_T . V_t. Features:
  title embedding, same-event flag, same-template flag, ladder offsets (threshold, date) parsed by code, log sibling
  count. The ridge is refit at each task on that date's rows, because a latent basis is not comparable across dates.
Titles only; no outcome (``Market.outcome``) is read anywhere.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from implied.forecaster.ladder import parse_key
from implied.forecaster.world import DAY, View

EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
W_MAX = 56  # longest panel window (days)
LOGIT_CLIP = 0.005  # panel prices clipped to [0.005, 0.995] before the logit
R_MAX = 8

M3_GRID = [(k, w, s) for k in (1, 3, 5, 10, 25, 50) for w in ("uniform", "softmax") for s in ("logit", "prob")]
M3_TAU = 0.05  # softmax temperature on cosine similarity
M4_GRID = [(W, kappa, r, a) for W in (14, 56) for kappa in (0.05, 0.2) for r in (2, 4, 8) for a in (0.03, 0.3, 3.0, 30.0)]
N_STRUCT = 5  # same_event, same_template, rel_threshold, rel_date, log1p(sibling count)


def cfg_key(cfg) -> str:
    return "|".join(str(x) for x in cfg)


def _plogit(p):
    p = np.clip(np.asarray(p, float), LOGIT_CLIP, 1 - LOGIT_CLIP)
    return np.log(p / (1 - p))


def norm_title(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


# ---------------------------------------------------------------------------------------------------------- embeddings
def embeddings(world, cache_dir) -> tuple[dict, np.ndarray, dict]:
    """Unit-norm MiniLM embeddings of every market title (titles only), cached on disk."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, "emb_minilm_titles.npz")
    ids = [m.id for m in world.index.markets]
    if os.path.exists(path):
        z = np.load(path, allow_pickle=False)
        if list(z["ids"]) == ids:
            return {m: i for i, m in enumerate(ids)}, z["emb"], {"model": EMB_MODEL, "cached": True}
    os.environ.setdefault("HF_HOME", os.path.join(cache_dir, "hf"))
    import torch
    from sentence_transformers import SentenceTransformer

    torch.manual_seed(0)
    model = SentenceTransformer(EMB_MODEL, device="cpu")
    titles = [world.markets[m].title for m in ids]
    emb = model.encode(titles, batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    np.savez(path, ids=np.array(ids), emb=emb)
    return {m: i for i, m in enumerate(ids)}, emb, {"model": EMB_MODEL, "cached": False}


# ------------------------------------------------------------------------------------------------------------- panel
def read_row(view: View, mid: str, t: int, W: int = W_MAX) -> np.ndarray:
    row = np.full(W, np.nan)
    for j in range(W):
        s = t - (W - 1 - j) * DAY
        assert s <= view.as_of, (mid, s, view.as_of)  # never read after as-of
        p = view.price(mid, s)
        if p is not None:
            row[j] = p
    return row


@dataclass
class DatePanel:
    t: int
    ids: list
    P: np.ndarray  # n x W_MAX prices (NaN = no price), last column = as-of
    hidden_union: frozenset
    si: dict = field(default_factory=dict)  # (W, kappa) -> (c, U, d, V)


def build_date_panel(world, t: int, hidden_union: frozenset) -> DatePanel:
    view = View(world.cache, t, frozenset(hidden_union))
    mask = world.index.open_mask(t)
    ids, rows = [], []
    for i in np.flatnonzero(mask):
        mid = world.index.markets[i].id
        if mid in hidden_union or view.price(mid) is None:
            continue
        ids.append(mid)
        rows.append(read_row(view, mid, t))
    P = np.array(rows) if rows else np.zeros((0, W_MAX))
    return DatePanel(t, ids, P, frozenset(hidden_union))


def extra_rows(world, task, panel: DatePanel) -> tuple[list, np.ndarray]:
    """Markets hidden by the date panel's union but shown by this task's own View (read through that View)."""
    view = task.view(world)
    own_hidden = set(view.hidden) | {task.target_id}
    mask = world.index.open_mask(task.as_of)
    ids, rows = [], []
    for mid in sorted(panel.hidden_union - own_hidden):
        pos = world.index.pos.get(mid)
        if pos is None or not mask[pos] or view.price(mid) is None:
            continue
        ids.append(mid)
        rows.append(read_row(view, mid, task.as_of))
    return ids, (np.array(rows) if rows else np.zeros((0, W_MAX)))


def soft_impute(X: np.ndarray, kappa: float, max_iter: int = 200, tol: float = 1e-5):
    """SoftImpute (Mazumder, Hastie, Tibshirani 2010) on a column-centred matrix with NaNs.
    Returns column means c, and U (n x R_MAX), d (R_MAX), V (W x R_MAX) of the fitted low-rank Z = U diag(d) V^T."""
    M = ~np.isnan(X)
    cnt = M.sum(0)
    c = np.where(cnt > 0, np.nansum(X, 0) / np.maximum(cnt, 1), 0.0)
    Xc = np.where(M, X - c, 0.0)
    lam = kappa * np.linalg.svd(Xc, compute_uv=False)[0] if Xc.size else 0.0
    Z = np.zeros_like(Xc)
    U = d = Vt = None
    for _ in range(max_iter):
        Y = np.where(M, Xc, Z)
        U, s, Vt = np.linalg.svd(Y, full_matrices=False)
        d = np.maximum(s - lam, 0.0)
        Zn = (U * d) @ Vt
        den = (Z ** 2).sum()
        done = den > 0 and ((Zn - Z) ** 2).sum() / den < tol
        Z = Zn
        if done:
            break
    R = min(R_MAX, len(d))
    U_, d_, V_ = np.zeros((X.shape[0], R_MAX)), np.zeros(R_MAX), np.zeros((X.shape[1], R_MAX))
    U_[:, :R], d_[:R], V_[:, :R] = U[:, :R], d[:R], Vt[:R].T
    return c, U_, d_, V_


def panel_factors(panel: DatePanel, W: int, kappa: float):
    key = (W, kappa)
    if key not in panel.si:
        panel.si[key] = soft_impute(_plogit(panel.P[:, W_MAX - W:]) if len(panel.ids) else np.zeros((0, W)), kappa)
    return panel.si[key]


def fold_in(x: np.ndarray, c: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Latent z (= U_i d) of a row not in the factorisation: least squares of its observed centred logits on V."""
    m = ~np.isnan(x)
    if not m.any():
        return np.zeros(V.shape[1])
    A = V[m]
    return np.linalg.solve(A.T @ A + 1e-6 * np.eye(A.shape[1]), A.T @ (_plogit(x[m]) - c[m]))


# ---------------------------------------------------------------------------------------------------------- features
def _key(world, mid):
    m = world.markets[mid]
    return parse_key(m.title, m.close_time, world.cache.first_ts(mid) or m.open_time)


def struct_features(world, target_id: str, row_ids: list, sib_count: dict) -> tuple[np.ndarray, np.ndarray]:
    """Rows' and target's structural features, relative to the target, from titles and metadata visible at as-of."""
    tm = world.markets[target_id]
    tser = tm.series
    tk = _key(world, target_id)
    F = np.zeros((len(row_ids), N_STRUCT))
    for i, mid in enumerate(row_ids):
        m = world.markets[mid]
        same = bool(tser) and m.series == tser
        F[i, 4] = math.log1p(sib_count.get(mid, 0))
        if not same:
            continue
        F[i, 0] = 1.0
        k = _key(world, mid)
        if k.template != tk.template:
            continue
        F[i, 1] = 1.0
        a, b = k.threshold, tk.threshold
        if a is not None and b is not None:
            r = math.log(a / b) if a > 0 and b > 0 else (a - b) / (abs(b) + 1.0)
            F[i, 2] = float(np.clip(r, -3, 3))
        if k.date is not None and tk.date is not None:
            F[i, 3] = float(np.clip((k.date - tk.date) / (30 * DAY), -6, 6))
    n_vis_sib = sum(1 for mid in row_ids if tser and world.markets[mid].series == tser)
    f_t = np.array([1.0, 1.0, 0.0, 0.0, math.log1p(n_vis_sib)])
    return F, f_t


def sibling_counts(world, ids: list) -> dict:
    by: dict = {}
    for mid in ids:
        s = world.markets[mid].series
        if s:
            by[s] = by.get(s, 0) + 1
    return {mid: (by.get(world.markets[mid].series, 1) - 1) if world.markets[mid].series else 0 for mid in ids}


# ------------------------------------------------------------------------------------------------------------ methods
def m3_predict(sims: np.ndarray, p_now: np.ndarray) -> dict:
    """kNN over title embeddings: every config in M3_GRID -> predicted probability."""
    out = {}
    if len(sims) == 0:
        return {cfg_key(c): 0.5 for c in M3_GRID}
    order = np.argsort(-sims, kind="stable")
    for k, w, s in M3_GRID:
        idx = order[:k]
        wt = np.ones(len(idx)) if w == "uniform" else np.exp((sims[idx] - sims[idx].max()) / M3_TAU)
        wt = wt / wt.sum()
        if s == "logit":
            p = 1 / (1 + math.exp(-float(wt @ _plogit(p_now[idx]))))
        else:
            p = float(wt @ p_now[idx])
        out[cfg_key((k, w, s))] = p
    return out


def ridge_eig(F: np.ndarray):
    mu = F.mean(0)
    Fc = F - mu
    lam, Q = np.linalg.eigh(Fc.T @ Fc)
    return mu, Fc, np.maximum(lam, 0.0), Q


def m4_predict(eig, f_t: np.ndarray, factors: dict, n_rows: int) -> dict:
    """factors: (W, kappa) -> (c, Zrows (n x R_MAX), V). For each M4 config: ridge features -> latent z, then
    logit = c_t + z_T[:r] . V_t[:r]."""
    mu, Fc, lam, Q = eig
    out = {}
    proj = Q.T @ (f_t - mu)  # target features in the eigenbasis
    for (W, kappa), (c, Zr, V) in factors.items():
        zbar = Zr.mean(0)
        B = Q.T @ (Fc.T @ (Zr - zbar))  # d x R_MAX in the eigenbasis
        for a in sorted({cfg[3] for cfg in M4_GRID}):
            z_t = zbar + (proj / (lam + a)) @ B
            for r in sorted({cfg[2] for cfg in M4_GRID}):
                x = c[-1] + float(z_t[:r] @ V[-1, :r])
                out[cfg_key((W, kappa, r, a))] = 1 / (1 + math.exp(-x))
    return out
