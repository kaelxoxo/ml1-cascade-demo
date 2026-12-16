#!/usr/bin/env python
"""
run_experiment.py - the complete experiment of our ML1 final-project proposal, in one file.

  "Extending TabPFN Beyond 10,000 Training Samples: A Confidence-Gated XGBoost-TabPFN Cascade
   with Hierarchical Context Selection for Tabular Classification"

It downloads the dataset, runs the four models on the same 5 x 3 stratified folds, and writes all
results (tables, t-tests, figures, a short report) into one output folder.

  M1  TabPFN v2, context = 10,000 stratified random training rows          (baseline)
  M2  XGBoost on all training rows                                          (reference)
  M3  cascade: XGBoost gate, deferred rows -> TabPFN v2 with M1's context  (ablation)
  M4  cascade: XGBoost gate, deferred rows -> TabPFN v2 with a hierarchical context (proposed)
  H1: M4 > M1     H2: M4 > M2     (one-sided corrected resampled t-test on AUNU, 15 folds)

=====================================================================================================
SETUP (Windows 11, NVIDIA GPU, done once)
=====================================================================================================
Easiest: double-click the RUN_*.bat file in this folder. It does the steps below and shows a menu.
On Google Colab: put this folder in Google Drive and open the .ipynb notebook in it (no setup needed).
By hand, in PowerShell inside this folder:
 1. Install Python 3.13 (or 3.12) with the python.org .exe installer (tick "Add python.exe to PATH").
 2. Update the NVIDIA driver (GeForce Experience / nvidia.com). Check with:  nvidia-smi
 3. Make a virtual environment:
        python -m venv venv
        .\\venv\\Scripts\\Activate.ps1
    (if PowerShell blocks the script:  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned)
 4. Install the GPU build of PyTorch FIRST, then the rest:
        python -m pip install --upgrade pip
        python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
        python -m pip install tabpfn==10.3.0 xgboost==3.4.1 scikit-learn==1.9.1 pandas==3.1.1 scipy==1.18.1 matplotlib==3.11.2
 5. Check:   python run_experiment.py --check
    It must print "CUDA available: True" and the GPU name.

No account is needed: the TabPFN v2 weights (about 100 MB) and the OpenML dataset download
automatically on the first run (internet needed once).

=====================================================================================================
RUNNING
=====================================================================================================
    python run_experiment.py --quick            # feasibility test: fold 1 only, prints the projected total time
    python run_experiment.py                    # full experiment: M1-M4, 5 folds x 3 repeats = 15 test folds
    python run_experiment.py --part m1-m3       # M1, M2, M3 only, on every fold (fast; works on free Colab)
    python run_experiment.py --part m4          # add M4 to the folds whose M1-M3 part is finished
    add --max-folds 10                          # only the first 10 test folds (= 5 folds x 2 repeats)

* Each fold has two parts. Part 1 (M1-M3) saves folds/base_XX.*; part 2 (M4) reads them and saves
  folds/fold_XX.json. The parts can run on different machines (e.g. M1-M3 on free Colab, M4 on a
  paid Colab GPU or a laptop), as long as they use the same results folder (copy it, or use one
  Google Drive folder). M4 uses exactly the folds, gate and deferred rows saved by part 1.
* Results go to results\\ next to this file (change with --out). Every finished part of a fold is
  saved, so the run can be stopped (Ctrl+C, closing the window, a Colab disconnect) and resumed by
  running the same command again. M4 also saves its progress inside a fold every 5 minutes.
* report.md is rebuilt after every finished part. With M4 missing on some folds it shows M1-M3 on
  all finished folds and the four models (with H1/H2) on the folds where M4 is finished.
* Keep the laptop plugged in and set Windows power mode to "Best performance"; turn off sleep.
* Only rebuild the summary (no GPU needed):  --summary-only
* Send back the whole results folder (results\\report.md is the readable summary).

=====================================================================================================
IMPLEMENTATION NOTES (settings of the proposal, Table 12, and the choices it leaves open)
=====================================================================================================
* Data: OpenML 42345 (Montgomery County traffic violations), target Violation.Type, 70,340 rows,
  19 categorical + 1 numeric (Year). No rows removed. Categorical levels -> integer codes fitted on
  the training part of each fold; a level unseen in the training part -> missing (NaN).
* Folds: RepeatedStratifiedKFold(5 folds, 3 repeats, seed 2026). Validation part = 20 % of each
  training part, stratified.
* XGBoost: learning rate 0.01, up to 20,000 rounds, early stopping 50 rounds on the validation part,
  other settings default (max_depth 6, hist). Integer codes are used as numeric inputs, the same
  inputs TabPFN gets. XGBoost is fitted on the 80 % fit part (the validation part is used for early
  stopping and for choosing the gate).
* TabPFN v2: the original Nature checkpoint (tabpfn-v2-classifier.ckpt) via
  TabPFNClassifier.create_default_for_version(V2), n_estimators = 4 (the TabPFN v2 release default),
  no fine-tuning, the 19 categorical columns passed as categorical_features_indices.
* Context size K = 10,000. If the GPU runs out of memory, K is lowered in steps of 1,000 once, at
  the start, and the chosen K is stored in results/config.json and used for every fold and model.
* Gate: m(x) = top-1 minus top-2 XGBoost probability; deferred shares tried 10/20/30/50 %; the share
  (tau = that quantile of the validation margins) and the output for deferred rows (TabPFN alone or
  the mean of TabPFN and XGBoost) are chosen by the highest validation AUNU of the cascade with the
  random context. The same tau is used by M3 and M4, so M3 and M4 defer exactly the same rows and
  differ ONLY in the context (clean ablation). The validation predictions use a context drawn from
  the fit part, never from the validation or test part.
* M4 output (TabPFN alone or mean with XGBoost) is chosen separately on validation, by log-loss on a
  random sample of deferred validation rows (--m4-val-rows, default 300), because every M4 row needs
  its own TabPFN call.
* Hierarchical context: for a deferred row x and each pair j in
  (Charge->Description, Driver.State->Driver.City, Make->Model) a training row gets 2 points if parent
  AND child match, 1 point if only the parent matches, else 0 (s = 0..6). The K highest-scoring
  training rows form the context, ties broken at random. Deferred rows with the same six levels share
  one context (one TabPFN call). Missing levels never match.
* Metrics on each test fold: AUNU (macro one-vs-rest AUC), accuracy, macro-F1, runtime (s), peak GPU
  memory (MB, PyTorch allocator), share of deferred rows, number of TabPFN contexts; plus AUNU on the
  deferred rows only. Test-fold probabilities of all models are saved (preds_*.npz) for later analyses.
* Statistics: corrected resampled t-test (Nadeau & Bengio), t = mean(d) / sqrt((1/n + n2/n1) var(d)),
  n = number of finished test folds (15 in the full design), n2/n1 = test rows / training rows,
  df = n - 1, one-sided.
"""

import argparse
import json
import os
import platform
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("TABPFN_MODEL_CACHE_SIZE", "1")      # keep the built model in memory between fits
os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*sending unauthenticated requests.*")

import numpy as np
import pandas as pd

TARGET = "Violation.Type"
NUMERIC = ["Year"]
PAIRS = [("Charge", "Description"), ("Driver.State", "Driver.City"), ("Make", "Model")]
MODELS = ["M1", "M2", "M3", "M4"]
MODEL_NAMES = {"M1": "TabPFN v2 (baseline)", "M2": "XGBoost alone",
               "M3": "Cascade + random context", "M4": "Cascade + hierarchical context (proposed)"}
SEED = 2026


def log(msg=""):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Tee:
    """Copy everything printed to the console into results/run_log.txt."""

    def __init__(self, stream, file):
        self.stream, self.file = stream, file

    def write(self, s):
        self.stream.write(s)
        self.file.write(s)

    def flush(self):
        self.stream.flush()
        self.file.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


# ------------------------------------------------------------------------------------------------
# environment
# ------------------------------------------------------------------------------------------------
def environment_info():
    import sklearn
    import torch
    import xgboost
    info = {"python": sys.version.split()[0], "os": platform.platform(), "cpu": platform.processor(),
            "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
            "xgboost": xgboost.__version__, "sklearn": sklearn.__version__, "pandas": pd.__version__}
    try:
        import tabpfn
        info["tabpfn"] = getattr(tabpfn, "__version__", "installed")
    except ImportError:
        info["tabpfn"] = "NOT INSTALLED"
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info["gpu"] = p.name
        info["gpu_memory_gb"] = round(p.total_memory / 1024 ** 3, 1)
    return info


def print_check(info):
    print("\nEnvironment")
    for k, v in info.items():
        print(f"  {k:15s} {v}")
    print(f"  CUDA available: {info['cuda_available']}")
    if not info["cuda_available"]:
        print("\n  !! PyTorch cannot see the GPU. Install the GPU build (step 4 of the setup):\n"
              "     python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126\n"
              "     If it still says False, update the NVIDIA driver and check `nvidia-smi`.")
    if info["tabpfn"] == "NOT INSTALLED":
        print("\n  !! tabpfn is missing:  python -m pip install tabpfn==10.3.0")
    print()


# ------------------------------------------------------------------------------------------------
# data
# ------------------------------------------------------------------------------------------------
def load_data(out_dir, arff_path=None):
    """Return (X DataFrame with str/NaN categoricals and float Year, y int array, class names)."""
    if arff_path:
        from scipy.io import arff
        raw, _ = arff.loadarff(arff_path)
        df = pd.DataFrame(raw)
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].map(lambda v: v.decode("utf-8") if isinstance(v, bytes) else v)
                df[c] = df[c].replace("?", np.nan)
    else:
        from sklearn.datasets import fetch_openml
        log("Loading OpenML dataset 42345 (downloads once) ...")
        df = fetch_openml(data_id=42345, as_frame=True, parser="pandas",
                          data_home=str(out_dir / "openml_cache")).frame
    y_raw = df[TARGET].astype(str)
    X = df.drop(columns=[TARGET])
    for c in X.columns:
        if c in NUMERIC:
            X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
        else:
            X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
            X[c] = X[c].map(lambda v: v if (isinstance(v, float) and np.isnan(v)) else str(v))
    classes = sorted(y_raw.unique())
    y = y_raw.map({c: i for i, c in enumerate(classes)}).to_numpy()
    return X.reset_index(drop=True), y, classes


def encode_fold(X, train_idx):
    """Integer codes fitted on the training part; unseen / missing -> NaN. Returns float matrix."""
    out = np.empty(X.shape, dtype=np.float64)
    for j, c in enumerate(X.columns):
        if c in NUMERIC:
            out[:, j] = X[c].to_numpy(dtype=float)
        else:
            levels = pd.Index(pd.unique(X[c].iloc[train_idx].dropna()))
            codes = levels.get_indexer(X[c])
            out[:, j] = np.where(codes < 0, np.nan, codes)
    return out


# ------------------------------------------------------------------------------------------------
# metrics
# ------------------------------------------------------------------------------------------------
def aunu(y, p, n_classes):
    from sklearn.metrics import roc_auc_score
    present = np.unique(y)
    if len(present) < 2:
        return float("nan")
    aucs = [roc_auc_score((y == c).astype(int), p[:, c]) for c in range(n_classes) if c in present]
    return float(np.mean(aucs))


def all_metrics(y, p, n_classes):
    from sklearn.metrics import accuracy_score, f1_score
    pred = p.argmax(1)
    return {"AUNU": aunu(y, p, n_classes), "accuracy": float(accuracy_score(y, pred)),
            "macro_F1": float(f1_score(y, pred, average="macro", labels=list(range(n_classes))))}


def log_loss(y, p):
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))))


def margin(p):
    s = np.sort(p, axis=1)
    return s[:, -1] - s[:, -2]


# ------------------------------------------------------------------------------------------------
# models
# ------------------------------------------------------------------------------------------------
def fit_xgb(X_fit, y_fit, X_val, y_val, n_classes, device, max_rounds):
    import xgboost as xgb
    params = dict(objective="multi:softprob", num_class=n_classes, learning_rate=0.01,
                  n_estimators=max_rounds, early_stopping_rounds=50, tree_method="hist",
                  eval_metric="mlogloss", random_state=SEED, n_jobs=-1, verbosity=0)
    try:
        m = xgb.XGBClassifier(device=device, **params)
        m.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
    except Exception as e:                                       # GPU build problem -> CPU
        if device == "cpu":
            raise
        log(f"  XGBoost on GPU failed ({e.__class__.__name__}); using CPU")
        m = xgb.XGBClassifier(device="cpu", **params)
        m.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
    return m


class TabPFNRunner:
    """Frozen TabPFN v2; fit = read a context, predict = one forward pass."""

    def __init__(self, cat_idx, n_classes, device, n_estimators, model_path=None):
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion
        from tabpfn.model_loading import prepend_cache_path
        self.n_classes = n_classes
        if model_path is None:                                   # TabPFN's cache dir (downloads if missing)
            model_path = prepend_cache_path("tabpfn-v2-classifier.ckpt")
        self.clf = TabPFNClassifier.create_default_for_version(
            ModelVersion.V2, model_path=str(model_path),
            n_estimators=n_estimators, device=device, categorical_features_indices=cat_idx,
            random_state=SEED)

    def predict(self, X_ctx, y_ctx, X_query):
        out = np.zeros((len(X_query), self.n_classes))
        if len(X_query) == 0:
            return out
        present = np.unique(y_ctx)
        if len(present) == 1:                                    # TabPFN needs two classes
            out[:, present[0]] = 1.0
            return out
        self.clf.fit(X_ctx, y_ctx)
        p = self.clf.predict_proba(X_query)
        out[:, np.asarray(self.clf.classes_, dtype=int)] = p
        return out


def stratified_sample(idx, y, k, rng):
    """k rows of idx with the class proportions of y[idx]."""
    if len(idx) <= k:
        return np.asarray(idx)
    from sklearn.model_selection import train_test_split
    take, _ = train_test_split(idx, train_size=k, stratify=y[idx], random_state=int(rng.integers(1 << 31)))
    return np.sort(take)


class HierContext:
    """Hierarchical match score over the three parent->child pairs (proposal eq. 4)."""

    def __init__(self, Xenc, columns, pool_idx, K, seed):
        col = {c: i for i, c in enumerate(columns)}
        self.pool = np.asarray(pool_idx)
        self.K = min(K, len(self.pool))
        self.P = [np.nan_to_num(Xenc[self.pool, col[p]], nan=-1).astype(np.int32) for p, _ in PAIRS]
        self.C = [np.nan_to_num(Xenc[self.pool, col[c]], nan=-1).astype(np.int32) for _, c in PAIRS]
        self.qcols = [(col[p], col[c]) for p, c in PAIRS]
        self.rng = np.random.default_rng(seed)

    def key(self, Xenc_rows):
        cols = [i for pc in self.qcols for i in pc]
        return np.nan_to_num(Xenc_rows[:, cols], nan=-1).astype(np.int64)

    def context(self, key_row):
        s = np.zeros(len(self.pool), dtype=np.float32)
        for j in range(len(PAIRS)):
            qp, qc = key_row[2 * j], key_row[2 * j + 1]
            if qp < 0:
                continue
            same_p = self.P[j] == qp
            s += same_p
            if qc >= 0:
                s += same_p & (self.C[j] == qc)
        s += self.rng.random(len(s), dtype=np.float32) * 0.5      # random tie-breaking
        top = np.argpartition(-s, self.K - 1)[: self.K]
        return self.pool[top]


def run_hier(runner, hc, Xenc, y, rows, label, ckpt_path=None, report_every=60.0):
    """TabPFN predictions for `rows`, one context per unique six-level key. Resumable."""
    probs = np.full((len(rows), runner.n_classes), np.nan)
    if len(rows) == 0:
        return probs, 0
    keys = hc.key(Xenc[rows])
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.ravel()
    done = np.zeros(len(uniq), dtype=bool)
    if ckpt_path is not None and ckpt_path.exists():
        z = np.load(ckpt_path)
        if z["probs"].shape == probs.shape and np.array_equal(z["rows"], rows):
            probs, done = z["probs"], z["done"]
            log(f"  {label}: resumed {done.sum()}/{len(uniq)} contexts")
    order = np.argsort(inv, kind="stable")
    starts = np.searchsorted(inv[order], np.arange(len(uniq)))
    ends = np.append(starts[1:], len(order))
    t0, last, last_save, n_new = time.time(), time.time(), time.time(), 0
    for g in range(len(uniq)):
        if done[g]:
            continue
        members = order[starts[g]:ends[g]]
        ctx = hc.context(uniq[g])
        probs[members] = runner.predict(Xenc[ctx], y[ctx], Xenc[rows[members]])
        done[g] = True
        n_new += 1
        now = time.time()
        if now - last > report_every:
            rate = (now - t0) / n_new
            log(f"  {label}: {done.sum()}/{len(uniq)} contexts, {rate:.2f} s each, "
                f"about {rate * (len(uniq) - done.sum()) / 60:.0f} min left")
            last = now
        if ckpt_path is not None and now - last_save > 300:
            np.savez(ckpt_path, probs=probs, done=done, rows=rows)
            last_save = now
    if ckpt_path is not None and ckpt_path.exists():
        ckpt_path.unlink()
    return probs, len(uniq)


# ------------------------------------------------------------------------------------------------
# GPU helpers
# ------------------------------------------------------------------------------------------------
def gpu_reset():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def gpu_peak_mb():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        return round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
    return float("nan")


def is_oom(e):
    return "out of memory" in str(e).lower() or e.__class__.__name__ == "OutOfMemoryError"


def choose_K(cfg, runner, Xenc, y, train_idx, test_idx):
    """Largest K <= requested that fits in GPU memory (probe once, then fixed for the whole study)."""
    K = cfg["K_requested"]
    rng = np.random.default_rng(SEED)
    while True:
        try:
            ctx = stratified_sample(train_idx, y, K, rng)
            gpu_reset()
            t = time.time()
            runner.predict(Xenc[ctx], y[ctx], Xenc[test_idx[:3000]])
            log(f"Context size K = {K} fits (peak GPU {gpu_peak_mb()} MB, {time.time() - t:.1f} s for 3000 rows)")
            return K
        except Exception as e:
            if not is_oom(e) or K - 1000 < 1000:
                raise
            log(f"K = {K} does not fit in GPU memory; trying {K - 1000}")
            K -= 1000


# ------------------------------------------------------------------------------------------------
# one fold
# ------------------------------------------------------------------------------------------------
def base_paths(out_dir, fold_id):
    d = out_dir / "folds"
    return d / f"base_{fold_id:02d}.json", d / f"base_{fold_id:02d}.npz"


def fold_path(out_dir, fold_id):
    return out_dir / "folds" / f"fold_{fold_id:02d}.json"


def save_npz(path, **arrays):
    """Write to a temporary name first, so a disconnect never leaves a half-written file behind."""
    tmp = path.with_name(path.stem + ".part.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def write_json(path, obj):
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def run_base(fold_id, train_idx, test_idx, X, y, n_classes, cfg, runner, device, out_dir, env):
    """Part 1 of a fold: M2, M1, the gate and M3. Saves everything M4 needs later."""
    from sklearn.model_selection import train_test_split
    t_fold = time.time()
    rng = np.random.default_rng(SEED + 1000 * fold_id)
    K = cfg["K"]
    Xenc = encode_fold(X, train_idx)
    y_te = y[test_idx]
    fit_idx, val_idx = train_test_split(train_idx, test_size=0.2, stratify=y[train_idx],
                                        random_state=SEED + fold_id)
    y_val = y[val_idx]
    res = {"fold": fold_id, "n_train": int(len(train_idx)), "n_test": int(len(test_idx)), "K": K,
           "gpu_base": env.get("gpu", "cpu")}

    # ---- M2: XGBoost -----------------------------------------------------------------------
    t = time.time()
    xgbm = fit_xgb(Xenc[fit_idx], y[fit_idx], Xenc[val_idx], y_val, n_classes, device, cfg["xgb_max_rounds"])
    p_val_x = xgbm.predict_proba(Xenc[val_idx])
    t_fit = time.time() - t
    t = time.time()
    p_te_x = xgbm.predict_proba(Xenc[test_idx])
    t_xgb = t_fit + time.time() - t
    res["xgb_best_iteration"] = int(xgbm.best_iteration)
    res["xgb_runtime_s"] = t_xgb
    res["M2"] = {**all_metrics(y_te, p_te_x, n_classes), "runtime_s": t_xgb, "gpu_peak_mb": float("nan")}
    log(f"  M2 XGBoost  AUNU {res['M2']['AUNU']:.4f}  ({t_xgb:.0f} s, {xgbm.best_iteration} rounds)")

    # ---- M1: TabPFN v2 with a random stratified context of K training rows ------------------
    ctx_rand = stratified_sample(train_idx, y, K, rng)
    gpu_reset()
    t = time.time()
    p_te_1 = runner.predict(Xenc[ctx_rand], y[ctx_rand], Xenc[test_idx])
    res["M1"] = {**all_metrics(y_te, p_te_1, n_classes), "runtime_s": time.time() - t, "gpu_peak_mb": gpu_peak_mb()}
    log(f"  M1 TabPFN   AUNU {res['M1']['AUNU']:.4f}  ({res['M1']['runtime_s']:.0f} s)")

    # ---- gate selection on validation (cascade with random context) --------------------------
    t = time.time()
    m_val = margin(p_val_x)
    shares = sorted(cfg["shares"])
    taus = {q: float(np.quantile(m_val, q)) for q in shares}
    cand = np.where(m_val < taus[shares[-1]])[0]                 # superset: largest share
    ctx_val = stratified_sample(fit_idx, y, K, rng)              # context from the fit part only
    p_val_t = np.zeros_like(p_val_x)
    p_val_t[cand] = runner.predict(Xenc[ctx_val], y[ctx_val], Xenc[val_idx[cand]])
    grid = []
    for q in shares:
        d = m_val < taus[q]
        for mode in ("tabpfn", "mean"):
            p = p_val_x.copy()
            p[d] = p_val_t[d] if mode == "tabpfn" else 0.5 * (p_val_t[d] + p_val_x[d])
            grid.append({"share": q, "tau": taus[q], "mode": mode, "val_AUNU": aunu(y_val, p, n_classes)})
    best = max(grid, key=lambda g: g["val_AUNU"])
    tau, mode3 = best["tau"], best["mode"]
    res["gate_grid"] = grid
    res["gate"] = {"share": best["share"], "tau": tau, "M3_mode": mode3, "val_AUNU_xgb": aunu(y_val, p_val_x, n_classes)}
    res["tuning_runtime_s"] = {"gate_M3": time.time() - t}
    log(f"  gate: defer {best['share']:.0%} (tau {tau:.4f}), M3 output = {mode3}, val AUNU {best['val_AUNU']:.4f} "
        f"vs XGB {res['gate']['val_AUNU_xgb']:.4f}")

    # rows of the validation part that M4 will use to pick its output (fixed now, run later)
    d_val = np.where(m_val < tau)[0]
    n_s = min(cfg["m4_val_rows"], len(d_val))
    s_val = np.sort(rng.choice(d_val, n_s, replace=False)) if n_s > 0 else np.array([], dtype=int)

    # ---- M3: deferred test rows -> TabPFN with M1's random context ---------------------------
    d_te = np.where(margin(p_te_x) < tau)[0]
    res["deferred_share_test"] = float(len(d_te) / len(test_idx))
    gpu_reset()
    t = time.time()
    p_d3 = runner.predict(Xenc[ctx_rand], y[ctx_rand], Xenc[test_idx[d_te]])
    p_te_3 = p_te_x.copy()
    p_te_3[d_te] = p_d3 if mode3 == "tabpfn" else 0.5 * (p_d3 + p_te_x[d_te])
    res["M3"] = {**all_metrics(y_te, p_te_3, n_classes), "runtime_s": t_xgb + time.time() - t,
                 "gpu_peak_mb": gpu_peak_mb(), "contexts": 1}
    log(f"  M3 cascade  AUNU {res['M3']['AUNU']:.4f}  ({len(d_te)} deferred rows)")

    yd = y_te[d_te]
    res["deferred_AUNU"] = {m: aunu(yd, p[d_te], n_classes) for m, p in (("M1", p_te_1), ("M2", p_te_x), ("M3", p_te_3))}
    res["base_runtime_s"] = time.time() - t_fold
    jpath, npath = base_paths(out_dir, fold_id)
    save_npz(npath, train_idx=train_idx, test_idx=test_idx, fit_idx=fit_idx, val_idx=val_idx, y_te=y_te,
             p_val_x=p_val_x, p_te_x=p_te_x, p_te_1=p_te_1, p_te_3=p_te_3, d_te=d_te, s_val=s_val)
    write_json(jpath, res)                                       # written last = part 1 of this fold is done
    return res


def run_m4(fold_id, X, y, n_classes, cfg, runner, out_dir, env):
    """Part 2 of a fold: M4, using the folds, gate and deferred rows saved by run_base."""
    t_fold = time.time()
    jpath, npath = base_paths(out_dir, fold_id)
    res = json.loads(jpath.read_text())
    z = np.load(npath)
    train_idx, test_idx, fit_idx, val_idx = z["train_idx"], z["test_idx"], z["fit_idx"], z["val_idx"]
    y_te, p_val_x, p_te_x, d_te, s_val = z["y_te"], z["p_val_x"], z["p_te_x"], z["d_te"], z["s_val"]
    K, tau = cfg["K"], res["gate"]["tau"]
    Xenc = encode_fold(X, train_idx)
    y_val = y[val_idx]
    res["gpu_m4"] = env.get("gpu", "cpu")

    # ---- M4 output mode on the sample of deferred validation rows ----------------------------
    t = time.time()
    if len(s_val) > 0:
        hc_val = HierContext(Xenc, list(X.columns), fit_idx, K, SEED + 7 * fold_id)
        p4v, _ = run_hier(runner, hc_val, Xenc, y, val_idx[s_val], "M4 validation")
        ll_t = log_loss(y_val[s_val], p4v)
        ll_m = log_loss(y_val[s_val], 0.5 * (p4v + p_val_x[s_val]))
        mode4 = "tabpfn" if ll_t <= ll_m else "mean"
        res["gate"].update({"M4_mode": mode4, "M4_val_rows": int(len(s_val)), "M4_val_logloss_tabpfn": ll_t,
                            "M4_val_logloss_mean": ll_m})
    else:
        mode4 = res["gate"]["M3_mode"]
        res["gate"].update({"M4_mode": mode4, "M4_val_rows": 0})
    res["tuning_runtime_s"]["M4_output_mode"] = time.time() - t
    log(f"  M4 output = {mode4}  ({res['tuning_runtime_s']['M4_output_mode']:.0f} s)")

    # ---- M4: deferred test rows -> TabPFN with hierarchical contexts from the training part --
    hc = HierContext(Xenc, list(X.columns), train_idx, K, SEED + 11 * fold_id)
    gpu_reset()
    t = time.time()
    p_d4, n_ctx = run_hier(runner, hc, Xenc, y, test_idx[d_te], "M4 test",
                           ckpt_path=out_dir / "folds" / f"m4_partial_{fold_id:02d}.npz")
    p_te_4 = p_te_x.copy()
    p_te_4[d_te] = p_d4 if mode4 == "tabpfn" else 0.5 * (p_d4 + p_te_x[d_te])
    res["M4"] = {**all_metrics(y_te, p_te_4, n_classes), "runtime_s": res["xgb_runtime_s"] + time.time() - t,
                 "gpu_peak_mb": gpu_peak_mb(), "contexts": int(n_ctx)}
    res["deferred_AUNU"]["M4"] = aunu(y_te[d_te], p_te_4[d_te], n_classes)
    log(f"  M4 cascade  AUNU {res['M4']['AUNU']:.4f}  ({n_ctx} contexts, {res['M4']['runtime_s']:.0f} s)")

    res["m4_runtime_s"] = time.time() - t_fold
    save_npz(out_dir / "folds" / f"preds_{fold_id:02d}.npz", test_idx=test_idx, y=y_te, deferred=d_te,
             M1=z["p_te_1"].astype(np.float32), M2=p_te_x.astype(np.float32), M3=z["p_te_3"].astype(np.float32),
             M4=p_te_4.astype(np.float32))
    write_json(fold_path(out_dir, fold_id), res)                 # written last = the whole fold is done
    return res


# ------------------------------------------------------------------------------------------------
# summary
# ------------------------------------------------------------------------------------------------
def corrected_ttest(a, b, ratio):
    """One-sided H: a > b. Returns mean diff, t, df, p."""
    from scipy import stats
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(d)
    if n < 2 or d.var(ddof=1) == 0:
        return (float(d.mean()) if n else float("nan")), float("nan"), n - 1, float("nan")
    t = d.mean() / np.sqrt((1 / n + ratio) * d.var(ddof=1))
    return float(d.mean()), float(t), n - 1, float(stats.t.sf(t, n - 1))


def load_results(out_dir):
    """Latest result per fold: the full fold file if M4 is done, else the M1-M3 file."""
    R = {}
    for f in sorted((out_dir / "folds").glob("base_*.json")):
        r = json.loads(f.read_text())
        R[r["fold"]] = r
    for f in sorted((out_dir / "folds").glob("fold_*.json")):
        r = json.loads(f.read_text())
        R[r["fold"]] = r
    return [R[k] for k in sorted(R)]


def summarize(out_dir, classes, cfg, env):
    R = load_results(out_dir)
    if not R:
        log("No finished folds yet.")
        return
    rows = []
    for r in R:
        for m in MODELS:
            if m not in r:
                continue
            rows.append({"fold": r["fold"], "model": m, **{k: r[m].get(k) for k in
                         ("AUNU", "accuracy", "macro_F1", "runtime_s", "gpu_peak_mb", "contexts")},
                         "deferred_AUNU": r["deferred_AUNU"].get(m),
                         "deferred_share": r["deferred_share_test"] if m in ("M3", "M4") else None})
    per_fold = pd.DataFrame(rows)
    per_fold.to_csv(out_dir / "per_fold_results.csv", index=False)
    piv = per_fold.pivot(index="fold", columns="model", values="AUNU").reindex(columns=MODELS)
    folds_all = list(piv.index)
    folds_m4 = list(piv.index[piv["M4"].notna()])

    metrics = ["AUNU", "accuracy", "macro_F1", "runtime_s", "gpu_peak_mb", "deferred_AUNU"]

    def table(models, folds):
        out = []
        for m in models:
            d = per_fold[(per_fold.model == m) & per_fold.fold.isin(folds)]
            row = {"model": m, "name": MODEL_NAMES[m], "folds": len(d)}
            for k in metrics:
                v = pd.to_numeric(d[k], errors="coerce")
                row[f"{k}_mean"], row[f"{k}_sd"] = v.mean(), v.std(ddof=1)
            out.append(row)
        return pd.DataFrame(out)

    summ_all = table(MODELS[:3], folds_all)
    summ_all.to_csv(out_dir / "summary_M1-M3.csv", index=False)
    summ_m4 = table(MODELS, folds_m4) if folds_m4 else None
    if summ_m4 is not None:
        summ_m4.to_csv(out_dir / "summary_all_models.csv", index=False)

    ratio = float(np.mean([r["n_test"] / r["n_train"] for r in R]))
    tests = []
    for name, a, b in [("H1", "M4", "M1"), ("H2", "M4", "M2"), ("-", "M4", "M3"),
                       ("-", "M3", "M1"), ("-", "M3", "M2"), ("-", "M2", "M1")]:
        folds = folds_m4 if "M4" in (a, b) else folds_all
        if not folds:
            continue
        md, t, df, p = corrected_ttest(piv.loc[folds, a], piv.loc[folds, b], ratio)
        tests.append({"hypothesis": name, "comparison": f"{a} > {b}", "mean_AUNU_diff": md,
                      "folds_better": int((piv.loc[folds, a] > piv.loc[folds, b]).sum()), "n_folds": len(folds),
                      "t": t, "df": df, "p_one_sided": p, "significant_0.05": bool(p < 0.05) if p == p else None})
    tests = pd.DataFrame(tests)
    tests.to_csv(out_dir / "ttests.csv", index=False)

    gates = pd.DataFrame([{"fold": r["fold"], **r["gate"], "deferred_share_test": r["deferred_share_test"],
                           "M4_contexts": r["M4"]["contexts"] if "M4" in r else None,
                           "xgb_rounds": r["xgb_best_iteration"], "gpu_base": r.get("gpu_base"),
                           "gpu_m4": r.get("gpu_m4"), "base_runtime_s": r.get("base_runtime_s"),
                           "m4_runtime_s": r.get("m4_runtime_s"),
                           **{f"tuning_{k}_s": v for k, v in r["tuning_runtime_s"].items()}} for r in R])
    gates.to_csv(out_dir / "gate_choices.csv", index=False)

    make_figures(out_dir, per_fold, piv)
    write_report(out_dir, summ_all, summ_m4, tests, gates, piv, folds_all, folds_m4, cfg, env, classes)
    log(f"Summary written to {out_dir}: M1-M3 on {len(folds_all)} folds, M4 on {len(folds_m4)} folds")


def make_figures(out_dir, per_fold, piv):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    colors = {"M1": "#4C72B0", "M2": "#8C8C8C", "M3": "#DD8452", "M4": "#55A868"}
    models = [m for m in MODELS if piv[m].notna().any()]
    n = len(models)

    # Figure A: AUNU per fold, paired lines
    fig, ax = plt.subplots(figsize=(3.4, 2.8), dpi=300)
    for _, row in piv.iterrows():
        ax.plot(range(n), [row[m] for m in models], color="#cccccc", lw=0.7, zorder=1)
    for i, m in enumerate(models):
        ax.scatter(np.full(len(piv), i), piv[m], s=12, color=colors[m], zorder=2)
        ax.hlines(piv[m].mean(), i - 0.25, i + 0.25, color="black", lw=1.5, zorder=3)
    ax.set_xticks(range(n), models)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylabel("AUNU on test fold")
    ax.set_title("AUNU per fold (bar = mean)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_aunu_per_fold.png")
    plt.close(fig)

    # Figure B: mean +- sd of four metrics
    mets = [("AUNU", "AUNU"), ("accuracy", "Accuracy"), ("macro_F1", "Macro-F1"), ("runtime_s", "Runtime (s)")]
    fig, axes = plt.subplots(2, 2, figsize=(3.4, 3.4), dpi=300)
    for ax, (k, lab) in zip(axes.ravel(), mets):
        g = per_fold.groupby("model")[k]
        mu, sd = g.mean().reindex(models), g.std(ddof=1).reindex(models).fillna(0)
        ax.bar(range(n), mu, yerr=sd, color=[colors[m] for m in models], capsize=2, width=0.7)
        ax.set_xticks(range(n), models)
        ax.set_title(lab, fontsize=9)
        if k != "runtime_s":
            ax.set_ylim(max(0, float((mu - sd).min()) - 0.02), min(1, float((mu + sd).max()) + 0.01))
    fig.tight_layout()
    fig.savefig(out_dir / "fig_metrics.png")
    plt.close(fig)


def write_report(out_dir, summ_all, summ_m4, tests, gates, piv, folds_all, folds_m4, cfg, env, classes):
    total = cfg["n_folds"] * cfg["n_repeats"]

    def table_lines(summ):
        out = ["| Model | AUNU | Accuracy | Macro-F1 | Runtime (s) | Peak GPU (MB) | AUNU on deferred rows |",
               "|---|---|---|---|---|---|---|"]
        for _, r in summ.iterrows():
            f = lambda k, d=4: (f"{r[k + '_mean']:.{d}f} ({r[k + '_sd']:.{d}f})"
                                if r[k + "_mean"] == r[k + "_mean"] else "-")
            out.append(f"| {r['model']} {r['name']} | {f('AUNU')} | {f('accuracy')} | {f('macro_F1')} | "
                       f"{f('runtime_s', 0)} | {f('gpu_peak_mb', 0)} | {f('deferred_AUNU')} |")
        return out

    L = ["# Results: confidence-gated XGBoost-TabPFN cascade", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by run_experiment.py.  ",
         f"M1-M3 finished on **{len(folds_all)} of {total}** test folds; M4 finished on **{len(folds_m4)} of {total}**.  ",
         f"Context size K = {cfg['K']}, TabPFN n_estimators = {cfg['n_estimators']}, classes = {', '.join(classes)}.", ""]
    if summ_m4 is not None:
        L += [f"## All four models, mean (sd) over the {len(folds_m4)} folds where M4 is finished", ""]
        L += table_lines(summ_m4) + [""]
    L += [f"## M1-M3, mean (sd) over all {len(folds_all)} finished folds", ""]
    L += table_lines(summ_all)
    L += ["", "Runtime of M3/M4 includes XGBoost; validation tuning time is in gate_choices.csv.", "",
          "## Corrected resampled t-tests on AUNU (one-sided)", "",
          "| Hyp. | Comparison | Mean diff | Folds better | t | df | p |", "|---|---|---|---|---|---|---|"]
    for _, r in tests.iterrows():
        L.append(f"| {r['hypothesis']} | {r['comparison']} | {r['mean_AUNU_diff']:+.4f} | "
                 f"{r['folds_better']}/{r['n_folds']} | {r['t']:.2f} | {r['df']} | {r['p_one_sided']:.4f} |")
    if not folds_m4:
        L += ["", "H1 and H2 need M4 and are not available yet."]
    gpus = sorted({str(g) for g in pd.concat([gates["gpu_base"], gates["gpu_m4"]]).dropna()})
    L += ["", "## Gate", "",
          f"Deferred share chosen per fold: {', '.join(f'{s:.0%}' for s in gates['share'])}.  ",
          f"Mean share of deferred test rows: {gates['deferred_share_test'].mean():.1%}.  ",
          f"M3 output: {gates['M3_mode'].value_counts().to_dict()}.  "]
    if folds_m4:
        L += [f"M4 output: {gates['M4_mode'].dropna().value_counts().to_dict()}.  ",
              f"Mean number of M4 contexts per fold: {pd.to_numeric(gates['M4_contexts']).mean():.0f}.  "]
    L += [f"GPUs used: {', '.join(gpus) if gpus else '-'}"
          + (" (runtimes come from different GPUs; compare them with care)." if len(gpus) > 1 else "."), "",
          "## Files", "",
          "- per_fold_results.csv: every metric of every model on every test fold",
          "- summary_M1-M3.csv, summary_all_models.csv, ttests.csv, gate_choices.csv: the tables above in full",
          "- fig_aunu_per_fold.png, fig_metrics.png: figures",
          "- folds/base_XX.*: M1-M3 part of a fold; folds/fold_XX.json: whole fold including M4; "
          "folds/preds_XX.npz: test probabilities of all models",
          "- config.json: settings of the run", "",
          "## Environment of this summary run", ""]
    L += [f"- {k}: {v}" for k, v in env.items()]
    (out_dir / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------------
# main
# ------------------------------------------------------------------------------------------------
def data_fingerprint(X, y):
    import hashlib
    h = hashlib.sha1(np.asarray(y, dtype=np.int64).tobytes())
    for c in X.columns:                                          # plain strings: same on every pandas version
        h.update(c.encode())
        h.update("\x1e".join(map(str, X[c].tolist())).encode())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("====")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results", help="output folder (default: results next to this file)")
    ap.add_argument("--arff", default=None, help="use a local ARFF copy instead of downloading from OpenML")
    ap.add_argument("--part", choices=["all", "m1-m3", "m4"], default="all",
                    help="all = M1-M4 fold by fold (default); m1-m3 = M1, M2, M3 only, for every fold; "
                         "m4 = add M4 to the folds whose M1-M3 part is finished")
    ap.add_argument("--max-folds", type=int, default=0,
                    help="only the first N test folds (e.g. 10 = 5 folds x 2 repeats); 0 = all")
    ap.add_argument("--quick", action="store_true", help="feasibility test: the first fold only")
    ap.add_argument("--check", action="store_true", help="only print the environment and exit")
    ap.add_argument("--summary-only", action="store_true", help="only rebuild the summary from finished folds")
    ap.add_argument("--allow-cpu", action="store_true", help="run without a GPU (very slow; for testing)")
    ap.add_argument("--K", type=int, default=10_000, help="context size (default 10000)")
    ap.add_argument("--n-estimators", type=int, default=4, help="TabPFN ensemble size (default 4)")
    ap.add_argument("--m4-val-rows", type=int, default=300, help="deferred validation rows used to pick M4's output")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--subsample", type=int, default=0, help="(testing) use only this many rows")
    ap.add_argument("--xgb-max-rounds", type=int, default=20_000)
    args = ap.parse_args()

    out_dir = Path(args.out) if Path(args.out).is_absolute() else Path(__file__).resolve().parent / args.out
    (out_dir / "folds").mkdir(parents=True, exist_ok=True)
    log_file = open(out_dir / "run_log.txt", "a", encoding="utf-8", buffering=1)
    sys.stdout, sys.stderr = Tee(sys.stdout, log_file), Tee(sys.stderr, log_file)
    print(f"\n===== run_experiment.py {' '.join(sys.argv[1:])}  ({time.strftime('%Y-%m-%d %H:%M:%S')}) =====")
    env = environment_info()
    print_check(env)
    if args.check:
        return
    if env["tabpfn"] == "NOT INSTALLED" and not args.summary_only:
        sys.exit(1)
    if not env["cuda_available"] and not args.allow_cpu and not args.summary_only:
        sys.exit("No GPU found by PyTorch - fix the setup first (or pass --allow-cpu for a tiny test).")
    device = "cuda" if env["cuda_available"] else "cpu"

    cfg_path = out_dir / "config.json"
    cfg = {"K_requested": args.K, "n_estimators": args.n_estimators, "shares": [0.1, 0.2, 0.3, 0.5],
           "m4_val_rows": args.m4_val_rows, "n_folds": args.folds, "n_repeats": args.repeats, "seed": SEED,
           "subsample": args.subsample, "xgb_max_rounds": args.xgb_max_rounds}
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        changed = [k for k in cfg if k in old and old[k] != cfg[k]]
        if changed:
            sys.exit(f"Settings differ from the run already in {out_dir} ({changed}). "
                     f"Use the same settings to resume, or a new --out folder.")
        cfg = old

    X, y, classes = load_data(out_dir, args.arff)
    if cfg["subsample"]:
        from sklearn.model_selection import train_test_split
        keep, _ = train_test_split(np.arange(len(y)), train_size=cfg["subsample"], stratify=y, random_state=SEED)
        X, y = X.iloc[np.sort(keep)].reset_index(drop=True), y[np.sort(keep)]
    n_classes = len(classes)
    log(f"Data: {len(y)} rows, {X.shape[1]} features, classes {dict(zip(classes, np.bincount(y)))}")
    fp = data_fingerprint(X, y)
    if cfg.get("data_fingerprint", fp) != fp:
        sys.exit("The dataset differs from the one the finished folds were computed on - stopping.")
    cfg["data_fingerprint"] = fp

    if args.summary_only:
        summarize(out_dir, classes, cfg, env)
        return

    from sklearn.model_selection import RepeatedStratifiedKFold
    splits = list(RepeatedStratifiedKFold(n_splits=cfg["n_folds"], n_repeats=cfg["n_repeats"],
                                          random_state=SEED).split(X, y))
    if args.max_folds:
        if args.max_folds % cfg["n_folds"]:
            log(f"Note: --max-folds {args.max_folds} is not a whole number of repeats of {cfg['n_folds']} folds.")
        splits = splits[:args.max_folds]
    if args.quick:
        splits = splits[:1]
    cat_idx = [j for j, c in enumerate(X.columns) if c not in NUMERIC]
    runner = TabPFNRunner(cat_idx, n_classes, device, cfg["n_estimators"])

    if "K" not in cfg:
        if args.part == "m4":
            sys.exit("Run the M1-M3 part first (no config with a context size K found in the results folder).")
        tr0, te0 = splits[0]
        cfg["K"] = choose_K(cfg, runner, encode_fold(X, tr0), y, tr0, te0)
    cfg_path.write_text(json.dumps(cfg, indent=2))

    n = len(splits)
    t_start, done_now = time.time(), 0
    for fid, (tr, te) in enumerate(splits):
        head = f"Fold {fid + 1}/{n} (repeat {fid // cfg['n_folds'] + 1}, fold {fid % cfg['n_folds'] + 1})"
        base_done = base_paths(out_dir, fid)[0].exists()
        m4_done = fold_path(out_dir, fid).exists()
        work = False
        if args.part in ("all", "m1-m3") and not base_done:
            log(f"{head}: M1-M3, {len(tr)} train / {len(te)} test rows")
            r = run_base(fid, tr, te, X, y, n_classes, cfg, runner, device, out_dir, env)
            log(f"{head}: M1-M3 done in {r['base_runtime_s'] / 60:.1f} min")
            base_done = work = True
        if args.part in ("all", "m4") and not m4_done:
            if not base_done:
                log(f"{head}: M1-M3 part not found - skipped (run the M1-M3 part first)")
                continue
            log(f"{head}: M4")
            r = run_m4(fid, X, y, n_classes, cfg, runner, out_dir, env)
            log(f"{head}: M4 done in {r['m4_runtime_s'] / 60:.1f} min")
            work = True
        if not work:
            log(f"{head}: already done - skipped")
            continue
        done_now += 1
        if args.part == "m1-m3":
            left = sum(not base_paths(out_dir, i)[0].exists() for i in range(n))
        else:
            left = sum(not fold_path(out_dir, i).exists() for i in range(n))
        log(f"{left} folds left for this part, about {(time.time() - t_start) / done_now * left / 3600:.1f} h to go.")
        summarize(out_dir, classes, cfg, env)                    # keep report.md up to date after every fold

    if args.quick:
        total = args.max_folds or cfg["n_folds"] * cfg["n_repeats"]
        b = json.loads(base_paths(out_dir, 0)[0].read_text()).get("base_runtime_s") if base_paths(out_dir, 0)[0].exists() else None
        m = json.loads(fold_path(out_dir, 0).read_text()).get("m4_runtime_s") if fold_path(out_dir, 0).exists() else None
        msg = "Feasibility test done (fold 1 is kept)."
        if b:
            msg += f" M1-M3: {b / 60:.1f} min per fold -> about {b * total / 3600:.1f} h for {total} folds."
        if m:
            msg += f" M4: {m / 60:.1f} min per fold -> about {m * total / 3600:.1f} h for {total} folds."
        log(msg)
    summarize(out_dir, classes, cfg, env)


if __name__ == "__main__":
    main()
