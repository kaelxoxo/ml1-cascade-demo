#!/usr/bin/env python
"""
Live demo of our proposed model (M4): confidence-gated XGBoost -> TabPFN v2 cascade with
hierarchical context selection, on the Montgomery County traffic-violations data.

    venv\\Scripts\\python.exe app.py            then open http://localhost:8765

The model code is imported from run_experiment.py (a copy of the experiment script) (same data loading, integer
encoding, XGBoost settings, TabPFN v2 runner and hierarchical context as the experiment).

What the demo does once at start-up:
  * loads the dataset and makes one stratified 10-fold split (seed 2026), using fold 1:
    63,306 training rows and 7,034 test rows;
  * fits XGBoost on 80 % of the training part with early stopping on the other 20 % (validation part),
    or loads it from cache/ if it was fitted before;
  * sets the gate tau = 10 % quantile of the validation margins (the experiment chose 10 % in every fold);
  * loads TabPFN v2 (the original Nature checkpoint, 4 ensemble members) and runs one warm-up call.

For each prediction: XGBoost gives probabilities and the margin; if the margin is below tau the row
is deferred: the 10,000 training rows with the highest hierarchical match score become the context
and TabPFN v2 predicts the row. M4's answer for a deferred row is the mean of the TabPFN and
XGBoost probabilities (the output the experiment chose in 8 of 10 folds).
"""
import argparse
import json
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_experiment as R  # noqa: E402  (a copy of ML1_Experiment/run_experiment.py)

ARFF = HERE / "data" / "Traffic_violations.arff"
CACHE = HERE / "cache"
STATIC = HERE / "static"
WEIGHTS = HERE / "weights" / "tabpfn-v2-classifier.ckpt"
K, N_FOLDS, FOLD, SHARE, N_EST = 10_000, 10, 0, 0.10, 4
HIER = [c for pair in R.PAIRS for c in pair]          # Charge, Description, Driver.State, Driver.City, Make, Model


def clean(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


class Cascade:
    def __init__(self, device):
        from sklearn.model_selection import StratifiedKFold, train_test_split
        CACHE.mkdir(exist_ok=True)
        self.device = device
        R.log("Loading the dataset ...")
        X, y, classes = R.load_data(CACHE, str(ARFF))
        self.X, self.y, self.classes, self.cols = X, y, classes, list(X.columns)
        self.nc = len(classes)
        tr, te = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=R.SEED).split(X, y))[FOLD]
        self.tr, self.te = tr, te
        self.levels = {c: pd.Index(pd.unique(X[c].iloc[tr].dropna())) for c in self.cols if c not in R.NUMERIC}
        self.Xenc = R.encode_fold(X, tr)
        fit, val = train_test_split(tr, test_size=0.2, stratify=y[tr], random_state=R.SEED + FOLD)
        self.n_fit, self.n_val = len(fit), len(val)
        self.xgb = self._xgb(fit, val)
        self.tau = float(np.quantile(R.margin(self.xgb.predict_proba(self.Xenc[val])), SHARE))
        p_te = self.xgb.predict_proba(self.Xenc[te])
        self.def_te = R.margin(p_te) < self.tau
        R.log(f"Gate tau = {self.tau:.4f}; {self.def_te.mean():.1%} of the {len(te):,} test rows are deferred")
        # The v2 checkpoint ships with the repo (weights/); without it TabPFN downloads it (29 MB).
        ckpt = WEIGHTS if WEIGHTS.exists() else None
        R.log("Loading TabPFN v2 from " + ("weights/" if ckpt else "TabPFN's cache (downloads 29 MB the first time)") + " ...")
        self.runner = R.TabPFNRunner([j for j, c in enumerate(self.cols) if c not in R.NUMERIC],
                                     self.nc, device, N_EST, model_path=ckpt)
        self.hc = R.HierContext(self.Xenc, self.cols, tr, K, R.SEED + 11 * FOLD)
        self.ctx_rand = R.stratified_sample(tr, y, K, np.random.default_rng(R.SEED + 1000 * FOLD))
        self.lock = threading.Lock()
        rng = np.random.default_rng(7)
        hard, easy = np.where(self.def_te)[0], np.where(~self.def_te)[0]
        self.examples = [int(i) for i in np.concatenate([rng.choice(hard, 8, replace=False),
                                                          rng.choice(easy, 4, replace=False)])]
        R.log("Warm-up TabPFN call ...")
        t = time.time()
        self.predict(self.row_values(self.examples[0]), run_m1=False, force=True)
        R.log(f"Ready (warm-up {time.time() - t:.0f} s)")

    def _xgb(self, fit, val):
        import xgboost as xgb
        path = CACHE / f"xgb_fold{FOLD + 1}.json"
        if path.exists():
            R.log(f"Loading XGBoost from {path.name}")
            m = xgb.XGBClassifier()
            m.load_model(path)
            try:
                m.set_params(device=self.device)
            except Exception:
                pass
            return m
        R.log("Fitting XGBoost on the fit part (first run only; saved to cache/) ...")
        t = time.time()
        m = R.fit_xgb(self.Xenc[fit], self.y[fit], self.Xenc[val], self.y[val], self.nc, self.device, 20_000)
        m.save_model(path)
        R.log(f"XGBoost: {m.best_iteration + 1} rounds, {time.time() - t:.0f} s")
        return m

    # ---------------------------------------------------------------- rows
    def row_values(self, pos):
        i = int(self.te[pos])
        return {c: clean(self.X.iat[i, j]) for j, c in enumerate(self.cols)}

    def encode(self, vals):
        row = np.full((1, len(self.cols)), np.nan)
        unseen = []
        for j, c in enumerate(self.cols):
            v = str(vals.get(c, "")).strip()
            if v == "":
                continue
            if c in R.NUMERIC:
                try:
                    row[0, j] = float(v)
                except ValueError:
                    pass
            else:
                k = self.levels[c].get_indexer([v])[0]
                if k >= 0:
                    row[0, j] = k
                else:
                    unseen.append(c)
        return row, unseen

    def scores(self, row):
        key = self.hc.key(row)[0]
        s = np.zeros(len(self.hc.pool), dtype=np.int16)
        same_child = []
        for j in range(len(R.PAIRS)):
            qp, qc = key[2 * j], key[2 * j + 1]
            sp = (self.hc.P[j] == qp) if qp >= 0 else np.zeros(len(s), bool)
            sc = sp & (self.hc.C[j] == qc) if qc >= 0 else np.zeros(len(s), bool)
            s += sp
            s += sc
            same_child.append([int(sc.sum()), int(sp.sum())])
        return key, s, same_child

    # ---------------------------------------------------------------- prediction
    def predict(self, vals, run_m1=False, force=False):
        row, unseen = self.encode(vals)
        t = time.time()
        px = self.xgb.predict_proba(row)[0]
        tx = time.time() - t
        srt = np.sort(px)
        m = float(srt[-1] - srt[-2])
        deferred = m < self.tau
        out = {"xgb": {"p": px.tolist(), "margin": m, "tau": self.tau, "deferred": bool(deferred), "sec": tx},
               "unseen": unseen}
        if deferred or force:
            key, s, same = self.scores(row)
            with self.lock:
                t = time.time()
                ctx = self.hc.context(key)
                pt = self.runner.predict(self.Xenc[ctx], self.y[ctx], row)[0]
                tt = time.time() - t
            out["tabpfn"] = {"p": pt.tolist(), "sec": tt, "score_counts": np.bincount(s, minlength=7).tolist(),
                             "min_score": int(np.sort(s)[-K]), "pairs": same,
                             "ctx_labels": np.bincount(self.y[ctx], minlength=self.nc).tolist()}
        if deferred:
            out["final"] = {"p": (0.5 * (np.array(out["tabpfn"]["p"]) + px)).tolist(),
                            "by": "Mean of TabPFN v2 and XGBoost (row was deferred)"}
        else:
            out["final"] = {"p": px.tolist(), "by": "XGBoost (confident, not deferred)"}
        if run_m1:
            with self.lock:
                t = time.time()
                p1 = self.runner.predict(self.Xenc[self.ctx_rand], self.y[self.ctx_rand], row)[0]
                out["m1"] = {"p": p1.tolist(), "sec": time.time() - t}
        return out

    def info(self):
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        return {"classes": self.classes, "tau": self.tau, "share": float(self.def_te.mean()), "K": K,
                "n_train": int(len(self.tr)), "n_fit": self.n_fit, "n_val": self.n_val, "n_test": int(len(self.te)),
                "fold": FOLD + 1, "n_folds": N_FOLDS, "device": gpu, "cols": self.cols, "hier": HIER,
                "levels": {c: sorted(map(str, self.levels[c])) for c in HIER},
                "examples": [self.example(p) for p in self.examples]}

    def example(self, pos):
        v = self.row_values(pos)
        return {"pos": pos, "hard": bool(self.def_te[pos]), "label": self.classes[self.y[self.te[pos]]],
                "text": f"{v['Make']} {v['Model']} · {v['Driver.City']}, {v['Driver.State']} · charge {v['Charge']}"}


MODEL = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path, _, query = self.path.partition("?")
        q = dict(p.split("=", 1) for p in query.split("&") if "=" in p)
        try:
            if path in ("/", "/index.html"):
                return self.send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            if path == "/api/info":
                return self.send(200, MODEL.info())
            if path == "/api/row":
                if q.get("kind") in ("hard", "easy"):
                    pool = np.where(MODEL.def_te == (q["kind"] == "hard"))[0]
                    pos = int(np.random.default_rng().choice(pool))
                else:
                    pos = int(q.get("pos", 0))
                ex = MODEL.example(pos)
                return self.send(200, {**ex, "values": MODEL.row_values(pos)})
            return self.send(404, {"error": "not found"})
        except Exception as e:
            return self.send(500, {"error": f"{e.__class__.__name__}: {e}"})

    def do_POST(self):
        if self.path != "/api/predict":
            return self.send(404, {"error": "not found"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            res = MODEL.predict(body.get("values", {}), bool(body.get("m1")), bool(body.get("force")))
            return self.send(200, res)
        except Exception as e:
            return self.send(500, {"error": f"{e.__class__.__name__}: {e}"})


def main():
    global MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--cpu", action="store_true", help="run on the CPU (slow)")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    import torch
    device = "cpu" if a.cpu or not torch.cuda.is_available() else "cuda"
    if device == "cpu":
        R.log("WARNING: no CUDA GPU found; TabPFN will be slow on the CPU")
    MODEL = Cascade(device)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://localhost:{a.port}"
    R.log(f"Demo running at {url}  (Ctrl+C to stop)")
    if not a.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
