"""Experiment runners: grouped CV, original split, ablations, statistics."""
import numpy as np, json, time, gc, keras
from scipy.stats import wilcoxon
from sklearn.model_selection import GroupKFold, KFold, train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from tos_lib import metrics, per_sample_mae, TOS_FLOOR
from train import fit_predict


def cv_baseline(Y, G, kind='mean', splitter=None):
    splitter = splitter or GroupKFold(5); P = np.zeros_like(Y)
    for tr, te in splitter.split(Y, Y, G):
        ref = Y[tr].mean(0) if kind == 'mean' else np.median(Y[tr], 0)
        P[te] = ref
    return P


def cv_rf(X, Y, G, k=3, seed=0, splitter=None):
    splitter = splitter or GroupKFold(5); P = np.zeros_like(Y)
    for tr, te in splitter.split(X, Y, G):
        pca = PCA(k).fit(Y[tr]); sc = StandardScaler().fit(X[tr])
        rf = RandomForestRegressor(500, min_samples_leaf=5, random_state=seed, n_jobs=-1)
        rf.fit(sc.transform(X[tr]), pca.transform(Y[tr]))
        P[te] = pca.inverse_transform(rf.predict(sc.transform(X[te])))
    return np.maximum(P, TOS_FLOOR)


def cv_deep(build, X, Y, G, seeds=(0,), splitter=None, **kw):
    splitter = splitter or GroupKFold(5)
    P = np.zeros((len(seeds),) + Y.shape, np.float32); hist = []; t = time.time()
    for f, (tr, te) in enumerate(splitter.split(X, Y, G)):
        for si, s in enumerate(seeds):
            p, h, _ = fit_predict(build, X[tr], Y[tr], X[te], G[tr], seed=s + 100 * f, **kw)
            P[si, te] = p; hist.append({k: [float(v) for v in vals] for k, vals in h.items()})
            keras.backend.clear_session(); gc.collect()
    return np.maximum(P.mean(0), TOS_FLOOR), hist, time.time() - t


def subject_bootstrap_ci(Y, P, G, n=2000, seed=0):
    rng = np.random.default_rng(seed); subs = np.unique(G); err = per_sample_mae(Y, P)
    by = {s: err[G == s] for s in subs}; vals = []
    for _ in range(n):
        pick = rng.choice(subs, len(subs)); vals.append(np.concatenate([by[s] for s in pick]).mean())
    return np.percentile(vals, [2.5, 97.5])


def subject_level_test(Y, P_model, P_ref, G):
    """Paired Wilcoxon signed-rank on subject-averaged MAE (n = number of subjects)."""
    subs = np.unique(G); a = per_sample_mae(Y, P_model); b = per_sample_mae(Y, P_ref)
    am = np.array([a[G == s].mean() for s in subs]); bm = np.array([b[G == s].mean() for s in subs])
    st = wilcoxon(am, bm)
    return dict(n_subjects=len(subs), median_diff=float(np.median(am - bm)), W=float(st.statistic), p=float(st.pvalue),
                n_better=int((am < bm).sum()))
