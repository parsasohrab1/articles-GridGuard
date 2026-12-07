import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from gridguard.data import load
from gridguard.conformal import quantile, predict_sets, scores_from_proba, metrics
from gridguard.pipeline import make_clf, fit_rules


def test_uci_load():
    d = load()
    assert d["X"].shape == (10000, 11) or d["X"].shape[0] == 10000
    assert 0.5 < d["unstable_share"] < 0.8


def test_conformal_exchangeable_coverage():
    rng = np.random.default_rng(0)
    # synthetic well-separated
    X = rng.normal(size=(3000, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    clf = make_clf("logistic").fit(X[:1000], y[:1000])
    pc = clf.predict_proba(X[1000:2000])
    pt = clf.predict_proba(X[2000:])
    q_pool, q_cls = fit_rules(pc, y[1000:2000], 0.1)
    S = predict_sets(pt, q_class=q_cls)
    m = metrics(S, y[2000:])
    assert m["coverage_stable"] >= 0.85
    assert m["coverage_unstable"] >= 0.85
