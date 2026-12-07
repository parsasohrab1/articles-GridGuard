"""Class-conditional conformal abstention under covariate shift."""
from __future__ import annotations
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from .data import load
from .conformal import scores_from_proba, quantile, predict_sets, metrics


def make_clf(name):
    if name == "logistic":
        return Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))])
    if name == "gb":
        return GradientBoostingClassifier(random_state=0)
    if name == "mlp":
        return Pipeline(
            [
                ("sc", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(64, 64),
                        max_iter=200,
                        early_stopping=True,
                        random_state=0,
                    ),
                ),
            ]
        )
    raise ValueError(name)


def density_ratio_weights(X_cal, X_te, seed=0):
    rng = np.random.default_rng(seed)
    X = np.vstack([X_cal, X_te])
    y = np.array([0] * len(X_cal) + [1] * len(X_te))
    # shuffle fit
    idx = rng.permutation(len(X))
    clf = Pipeline(
        [("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))]
    ).fit(X[idx], y[idx])
    p = np.clip(clf.predict_proba(X_cal)[:, 1], 1e-3, 1 - 1e-3)
    # w(x) ~ p_te / p_cal ≈ p / (1-p)
    return p / (1 - p)


def tilt_sample(X, y, z, beta, n, rng):
    w = np.exp(beta * z)
    w = w / w.sum()
    idx = rng.choice(len(X), size=n, replace=True, p=w)
    return X[idx], y[idx], w[idx]


def fit_rules(proba_cal, y_cal, alpha, weights=None):
    sc = scores_from_proba(proba_cal, y_cal)
    q_pool = quantile(sc, alpha, weights)
    q_class = []
    for k in range(proba_cal.shape[1]):
        m = y_cal == k
        ww = None if weights is None else weights[m]
        q_class.append(quantile(sc[m], alpha, ww))
    return q_pool, q_class


def run_audit(n_rep=12, alpha=0.05, betas=(0.0, 1.0, 2.0), seed=0):
    data = load()
    X, y = data["X"], data["y"]
    # direction scores
    # tau* reaction times are first 4 features typically
    names = data["feature_names"]
    tau_idx = [i for i, n in enumerate(names) if n.startswith("tau")]
    g_idx = [i for i, n in enumerate(names) if n.startswith("g")]
    p_idx = [i for i, n in enumerate(names) if n.startswith("p")]
    directions = {
        "reaction_time": X[:, tau_idx].mean(1),
        "price_elasticity": X[:, g_idx].mean(1),
        "consumption": -X[:, p_idx].mean(1) if p_idx else X[:, 0],
    }
    for k in list(directions):
        z = directions[k]
        directions[k] = (z - z.mean()) / (z.std() + 1e-12)

    clf_names = ["logistic", "gb", "mlp"]
    out = {
        "dataset": {"doi": data["doi"], "url": data["url"], "n": int(len(y)), "unstable_share": data["unstable_share"]},
        "alpha": alpha,
        "no_shift": {},
        "graded_shift": {},
        "disjoint": {},
    }
    rng = np.random.default_rng(seed)

    # no-shift class-wise
    for cname in clf_names:
        rows = []
        for r in range(n_rep):
            idx = rng.permutation(len(X))
            tr, ca, te = idx[:3000], idx[3000:6000], idx[6000:10000]
            clf = make_clf(cname).fit(X[tr], y[tr])
            pc = clf.predict_proba(X[ca])
            pt = clf.predict_proba(X[te])
            q_pool, q_cls = fit_rules(pc, y[ca], alpha)
            S = predict_sets(pt, q_class=q_cls)
            m = metrics(S, y[te])
            m["accuracy"] = float((clf.predict(X[te]) == y[te]).mean())
            rows.append(m)
        out["no_shift"][cname] = {k: float(np.mean([row[k] for row in rows])) for k in rows[0]}

    # graded shift
    for direction, z in directions.items():
        out["graded_shift"][direction] = {}
        for beta in betas:
            out["graded_shift"][direction][str(beta)] = {}
            for cname in clf_names:
                bucket = {"classwise": [], "weighted_pooled": [], "weighted_classwise": []}
                for r in range(n_rep):
                    idx = rng.permutation(len(X))
                    tr, ca, pool = idx[:3000], idx[3000:6000], idx[6000:]
                    clf = make_clf(cname).fit(X[tr], y[tr])
                    Xp, yp, _ = tilt_sample(X[pool], y[pool], z[pool], beta, 4000, rng)
                    pc = clf.predict_proba(X[ca])
                    pt = clf.predict_proba(Xp)
                    # known weights ~ exp(beta z) normalized on cal vs conceptual
                    w_known = np.exp(beta * z[ca])
                    w_est = density_ratio_weights(X[ca], Xp, seed=seed + r)
                    # unweighted classwise
                    _, q_cls = fit_rules(pc, y[ca], alpha)
                    bucket["classwise"].append(metrics(predict_sets(pt, q_class=q_cls), yp))
                    # weighted pooled
                    q_pool, _ = fit_rules(pc, y[ca], alpha, w_est)
                    bucket["weighted_pooled"].append(metrics(predict_sets(pt, q_pooled=q_pool), yp))
                    # weighted classwise
                    _, q_cls_w = fit_rules(pc, y[ca], alpha, w_est)
                    bucket["weighted_classwise"].append(metrics(predict_sets(pt, q_class=q_cls_w), yp))
                out["graded_shift"][direction][str(beta)][cname] = {
                    rule: {k: float(np.mean([row[k] for row in rows if row[k] is not None])) for k in rows[0]}
                    for rule, rows in bucket.items()
                }

    # disjoint range on reaction time
    z = directions["reaction_time"]
    thr60, thr80 = np.quantile(z, 0.6), np.quantile(z, 0.8)
    low, high = z <= thr60, z >= thr80
    rows = []
    for r in range(n_rep):
        idx_low = np.where(low)[0]
        idx_high = np.where(high)[0]
        rng.shuffle(idx_low)
        tr, ca = idx_low[:3600], idx_low[3600:6000]
        te = idx_high
        if len(tr) < 1000 or len(ca) < 500 or len(te) < 100:
            continue
        clf = make_clf("gb").fit(X[tr], y[tr])
        pc = clf.predict_proba(X[ca])
        pt = clf.predict_proba(X[te])
        w = density_ratio_weights(X[ca], X[te], seed=seed + r)
        _, q_cls = fit_rules(pc, y[ca], alpha, w)
        S = predict_sets(pt, q_class=q_cls)
        m = metrics(S, y[te])
        m["n_test"] = int(len(te))
        rows.append(m)
    out["disjoint"] = {k: float(np.mean([row[k] for row in rows if row[k] is not None])) for k in rows[0]} if rows else {}
    return out
