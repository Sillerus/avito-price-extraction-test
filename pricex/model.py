"""Two-stage candidate ranker.

Stage 1: LightGBM (+ logistic regression) scores every candidate span independently.
Stage 2: LightGBM re-scores candidates using stage-1 out-of-fold scores of the *other*
candidates of the same dialog (is there a likelier offer with a higher value? a later one? ...).
Per dialog we take the best candidate and return it if its score passes a per-vertical threshold,
otherwise NONE.
"""
import collections
import time

import lightgbm as lgb
import numpy as np
import scipy.sparse as sps
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .candidates import learn_suffixes
from .features import featurize

VERTICALS = ['Goods', 'Realty', 'Services', 'Transport']

P1 = dict(objective='binary', learning_rate=0.05, num_leaves=63, min_data_in_leaf=20,
          feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
          verbose=-1, seed=42, num_threads=0)
P2 = dict(objective='binary', learning_rate=0.03, num_leaves=31, min_data_in_leaf=30,
          feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=3.0,
          verbose=-1, seed=7, num_threads=0)
ROUNDS1, ROUNDS2 = 450, 500


# ----------------------------------------------------------------------------- metric
def macro_f1(df_true, pred):
    """Competition metric. df_true: chat_id, vertical, target; pred: dict chat_id -> str."""
    f1s = {}
    for v, g in df_true.groupby('vertical'):
        P = T = C = 0
        for cid, t in zip(g.chat_id, g.target):
            p = pred.get(cid, 'NONE')
            P += p != 'NONE'
            T += t != 'NONE'
            C += (p != 'NONE' and p == t)
        f1s[v] = 2 * C / (P + T) if P + T else 1.0
    return float(np.mean(list(f1s.values()))), f1s


# ----------------------------------------------------------------------------- helpers
def build_vocab(sp_rows, min_count=3):
    cnt = collections.Counter(f for r in sp_rows for f in r)
    keep = sorted(f for f, c in cnt.items() if c >= min_count)
    return {f: i for i, f in enumerate(keep)}


def sparse_rows(sp_rows, vocab):
    ind, ptr = [], [0]
    for r in sp_rows:
        ids = sorted(set(vocab[f] for f in r if f in vocab))
        ind.extend(ids)
        ptr.append(len(ind))
    return sps.csr_matrix((np.ones(len(ind), np.float32), ind, ptr), shape=(len(sp_rows), len(vocab)))


def folds_by_dialog(meta, k=5, seed=0):
    ids = sorted(set(m.chat_id for m in meta))
    rng = np.random.RandomState(seed)
    rng.shuffle(ids)
    fold = {d: i % k for i, d in enumerate(ids)}
    return np.array([fold[m.chat_id] for m in meta])


def best_per_dialog(meta, scores):
    best = {}
    for m, s in zip(meta, scores):
        if m.chat_id not in best or s > best[m.chat_id][0]:
            best[m.chat_id] = (float(s), m.text, m.vertical)
    return best


def apply_thresholds(best, thr, all_ids, default=0.5):
    pred = {cid: 'NONE' for cid in all_ids}
    for cid, (s, text, vert) in best.items():
        if s >= thr.get(vert, default):
            pred[cid] = text
    return pred


def tune_thresholds(best, df_true, grid=np.arange(0.10, 0.80, 0.01)):
    thr = {}
    for v, g in df_true.groupby('vertical'):
        ids = set(g.chat_id)
        sub = {k: b for k, b in best.items() if k in ids}
        scores = [(t, macro_f1(g, apply_thresholds(sub, {v: t}, ids))[1][v]) for t in grid]
        # smooth the curve a little: threshold noise matters with few positives (Services)
        f = np.array([s for _, s in scores])
        fs = np.convolve(np.pad(f, 2, mode='edge'), np.ones(5) / 5, mode='valid')
        thr[v] = round(float(grid[int(fs.argmax())]), 2)
    return thr


def stage2_features(meta, dense, s1):
    """Aggregate stage-1 scores over the other candidates of the same dialog."""
    by = collections.defaultdict(list)
    for i, m in enumerate(meta):
        by[m.chat_id].append(i)
    out = np.zeros((len(meta), 22), np.float32)
    for idx in by.values():
        sc = s1[idx]
        vn = np.array([meta[i].vn for i in idx])
        order = dense[idx, 4] + dense[idx, 10]  # message index + relative position
        mx = sc.max()
        ranks = (-sc).argsort().argsort()
        for j, i in enumerate(idx):
            same = np.abs(vn - vn[j]) <= 1e-6 * max(1, abs(vn[j]))
            higher = vn > vn[j] * 1.0001
            lower = vn < vn[j] * 0.9999
            later, earlier = order > order[j], order < order[j]
            so = order[same]
            likely = sc > 0.2
            out[i] = [
                sc[j], mx, sc[j] / (mx + 1e-9), ranks[j], len(idx),
                sc[higher].max() if higher.any() else -1,
                sc[lower].max() if lower.any() else -1,
                sc[later & ~same].max() if (later & ~same).any() else -1,
                sc[earlier & ~same].max() if (earlier & ~same).any() else -1,
                sc[same].sum(), same.sum(),
                int(order[j] == so.min()), int(order[j] == so.max()),
                ((sc > 0.3) & higher).sum(), ((sc > 0.1) & higher).sum(),
                int(not ((sc > 0.3) & higher).any()), int(not ((sc > 0.1) & higher).any()),
                np.sort(sc)[-2] if len(sc) > 1 else -1,
                sc[same & (np.arange(len(idx)) != j)].max() if same.sum() > 1 else -1,
                sc[later].max() if later.any() else -1,
                len(set(np.round(vn[likely], 4))),
                vn[j] / vn[likely].max() if likely.any() and vn[likely].max() > 0 else -1,
            ]
    return out


# ----------------------------------------------------------------------------- model
class PriceExtractor:
    def __init__(self, n_folds=5, use_lr=True, verbose=True):
        self.n_folds, self.use_lr, self.verbose = n_folds, use_lr, verbose

    def log(self, *a):
        if self.verbose:
            print(f'[{time.time() - self._t0:6.0f}s]', *a, flush=True)

    # ---- stage 1 ------------------------------------------------------------
    def _lr_matrix(self, D, Ssp):
        dl = np.sign(D) * np.log1p(np.abs(D))
        dl = self.scaler.transform(dl).astype(np.float32)
        return sps.hstack([sps.csr_matrix(dl), sparse_rows(Ssp, self.vocab)]).tocsr()

    def fit_stage1(self, df):
        self._t0 = time.time()
        self.train_df = df
        self.suffix_shapes = learn_suffixes(df.target)
        D, S, M = featurize(df, self.suffix_shapes)
        self.vocab = build_vocab(S, 3)
        X = sps.hstack([sps.csr_matrix(D), sparse_rows(S, self.vocab)]).tocsr()
        y = np.array([m.label for m in M])
        self.log(f'candidates: {X.shape[0]}, features: {X.shape[1]}, positives: {y.sum()}')
        if self.use_lr:
            self.scaler = StandardScaler().fit(np.sign(D) * np.log1p(np.abs(D)))
            XL = self._lr_matrix(D, S)
        folds = folds_by_dialog(M, self.n_folds, seed=0)
        oof = {'gbm': np.zeros(len(y))}
        if self.use_lr:
            oof['lr'] = np.zeros(len(y))
        for f in range(self.n_folds):
            tr, te = folds != f, folds == f
            m = lgb.train(P1, lgb.Dataset(X[tr], y[tr]), ROUNDS1)
            oof['gbm'][te] = m.predict(X[te])
            if self.use_lr:
                lr = LogisticRegression(C=0.3, max_iter=2000, solver='liblinear').fit(XL[tr], y[tr])
                oof['lr'][te] = lr.predict_proba(XL[te])[:, 1]
            self.log(f'stage-1 fold {f} done')
        self.gbm1 = lgb.train(P1, lgb.Dataset(X, y), ROUNDS1)
        if self.use_lr:
            self.lr1 = LogisticRegression(C=0.3, max_iter=2000, solver='liblinear').fit(XL, y)
        self.D, self.M, self.X, self.y, self.folds, self.oof1 = D, M, X, y, folds, oof
        for k, s in oof.items():
            b = best_per_dialog(M, s)
            thr = tune_thresholds(b, df)
            self.log(f'stage-1 {k} OOF macro-F1:', macro_f1(df, apply_thresholds(b, thr, df.chat_id)))
        return self

    # ---- stage 2 ------------------------------------------------------------
    def _stage2_matrix(self, M, D, X, s1, extra):
        A = [stage2_features(M, D, s1[k]) for k in sorted(s1)]
        A += [stage2_features(M, D, extra[k]) for k in sorted(extra)]
        return sps.hstack([sps.csr_matrix(np.hstack(A)), X]).tocsr()

    def fit_stage2(self, extra_oof=None):
        """extra_oof: optional dict name -> OOF scores of an external candidate scorer
        (aligned with self.M), e.g. a fine-tuned transformer."""
        self.extra_names = sorted(extra_oof or {})
        X2 = self._stage2_matrix(self.M, self.D, self.X, self.oof1, extra_oof or {})
        y = self.y
        folds = folds_by_dialog(self.M, self.n_folds, seed=1)
        oof2 = np.zeros(len(y))
        for f in range(self.n_folds):
            m = lgb.train(P2, lgb.Dataset(X2[folds != f], y[folds != f]), ROUNDS2)
            oof2[folds == f] = m.predict(X2[folds == f])
        self.gbm2 = lgb.train(P2, lgb.Dataset(X2, y), ROUNDS2)
        self.oof2 = oof2
        self.oof_best = best_per_dialog(self.M, oof2)
        self.thresholds = tune_thresholds(self.oof_best, self.train_df)
        self.oof_pred = apply_thresholds(self.oof_best, self.thresholds, self.train_df.chat_id)
        self.cv_score = macro_f1(self.train_df, self.oof_pred)
        self.log('thresholds:', self.thresholds)
        self.log('stage-2 OOF macro-F1:', self.cv_score)
        return self

    def fit(self, df, extra_oof=None):
        return self.fit_stage1(df).fit_stage2(extra_oof)

    # ---- inference ----------------------------------------------------------
    def candidates(self, df):
        D, S, M = featurize(df, self.suffix_shapes)
        return D, S, M

    def _X(self, D, S):
        return sps.hstack([sps.csr_matrix(D), sparse_rows(S, self.vocab)]).tocsr()

    def predict_stage1_gbm(self, cands):
        D, S, M = cands
        return self.gbm1.predict(self._X(D, S)) if M else np.zeros(0)

    def predict_scores(self, df, extra=None, cands=None):
        D, S, M = cands if cands is not None else self.candidates(df)
        if not M:
            return M, np.zeros(0)
        X = self._X(D, S)
        s1 = {'gbm': self.gbm1.predict(X)}
        if self.use_lr:
            s1['lr'] = self.lr1.predict_proba(self._lr_matrix(D, S))[:, 1]
        X2 = self._stage2_matrix(M, D, X, s1, extra or {})
        return M, self.gbm2.predict(X2)

    def predict(self, df, extra=None, cands=None):
        M, s = self.predict_scores(df, extra, cands)
        return apply_thresholds(best_per_dialog(M, s), self.thresholds, df.chat_id)
