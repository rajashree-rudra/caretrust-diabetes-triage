"""caretrust: triage rules with silent-miss guarantees for a calibrated binary risk model.

Decision codes: 0 = auto-negative, 1 = auto-positive, 2 = refer to a clinician.
Silent miss rate = share of all positive cases that are auto-negative.

    from caretrust import Triage, audit, combine_groups
    rule = Triage("riskband", alpha=0.10, delta=0.10, tau=0.2).fit(p_cal, y_cal)   # certified: P(miss <= alpha) >= 1 - delta
    code = rule.predict(p_new)
    report = audit(code, y_new, {"Age": age_labels, "Income": income_labels}, alpha=0.10)

With groups=..., every group is calibrated separately and, if delta is given, certified at delta / G,
so that with probability >= 1 - delta all groups satisfy the target at once. Fix the groups in advance.
"""
import numpy as np
import pandas as pd
from scipy.stats import beta as _beta

__all__ = ["Triage", "audit", "combine_groups", "conformal_thresholds", "riskband_cutoff",
           "triage_sets", "silent_miss", "reviewer_total_miss"]


def conformal_thresholds(p_cal, y_cal, alpha1, alpha0, delta=None):
    """Class-conditional split-conformal thresholds (q1, q0) for scores s(x,1)=1-p, s(x,0)=p.
    delta=None: standard rank, guarantee holds in expectation over calibration sets.
    delta given: rank from the Beta distribution of order-statistic coverage, so the guarantee holds
    with probability >= 1 - delta for one calibration set."""
    p_cal = np.asarray(p_cal, float); y_cal = np.asarray(y_cal).astype(int)
    s1 = np.sort(1 - p_cal[y_cal == 1]); n1 = len(s1)
    s0 = np.sort(p_cal[y_cal == 0]);     n0 = len(s0)
    if n1 == 0 or n0 == 0:
        raise ValueError("calibration data needs both classes")
    if delta is None:
        k1 = min(int(np.ceil((n1 + 1) * (1 - alpha1))), n1)
    else:
        ks = np.arange(1, n1 + 1)
        ok = _beta.cdf(1 - alpha1, ks, n1 + 1 - ks) <= delta
        k1 = int(np.argmax(ok)) + 1 if ok.any() else n1
    k0 = min(int(np.ceil((n0 + 1) * (1 - alpha0))), n0)
    return s1[k1 - 1], s0[k0 - 1]


def triage_sets(p, q1, q0):
    """Prediction sets -> (auto_negative, auto_positive, refer) boolean arrays."""
    in1 = (1 - p) <= q1
    in0 = p <= q0
    auto_neg = in0 & ~in1
    auto_pos = in1 & ~in0
    return auto_neg, auto_pos, ~(auto_neg | auto_pos)


def riskband_cutoff(p_cal, y_cal, alpha, tau, delta=None):
    """Risk-band referral: cases with p < tau are auto-negative below the returned cutoff and referred above it.
    delta=None: smallest referral depth whose empirical silent miss is <= alpha.
    delta given: smallest depth whose one-sided Clopper-Pearson upper bound is <= alpha (fixed-sequence test)."""
    p_cal = np.asarray(p_cal, float); y_cal = np.asarray(y_cal).astype(int)
    pool = np.where(p_cal < tau)[0]
    order = pool[np.argsort(-p_cal[pool])]
    cum = np.concatenate([[0], np.cumsum(y_cal[order])])
    D = int(y_cal.sum())
    missed = (cum[-1] - cum).astype(int)
    if delta is None:
        score = missed / D
    else:
        score = np.ones(len(missed)); m = missed < D
        score[m] = _beta.ppf(1 - delta, missed[m] + 1, D - missed[m])
    k = int(np.argmax(score <= alpha)) if (score <= alpha).any() else len(order)
    return p_cal[order[k - 1]] if k > 0 else tau


class Triage:
    """rule: 'riskband' (needs tau) or 'conformal' (two-sided; alpha_neg is the class-0 level)."""

    def __init__(self, rule="riskband", alpha=0.10, delta=None, alpha_neg=0.10, tau=None, min_each=30):
        if rule not in ("riskband", "conformal"):
            raise ValueError("rule must be 'riskband' or 'conformal'")
        if rule == "riskband" and tau is None:
            raise ValueError("riskband needs tau (the decision threshold of the risk model)")
        self.rule, self.alpha, self.delta = rule, alpha, delta
        self.alpha_neg, self.tau, self.min_each = alpha_neg, tau, min_each

    def _fit_one(self, p, y, delta):
        if self.rule == "conformal":
            return conformal_thresholds(p, y, self.alpha, self.alpha_neg, delta)
        return riskband_cutoff(p, y, self.alpha, self.tau, delta)

    def fit(self, p_cal, y_cal, groups=None):
        p_cal = np.asarray(p_cal, float); y_cal = np.asarray(y_cal).astype(int)
        self.params_, self.fallback_ = {}, []
        if groups is None:
            self.groupwise_ = False
            self.marginal_ = self._fit_one(p_cal, y_cal, self.delta)
            return self
        self.groupwise_ = True
        groups = np.asarray(groups).astype(str)
        levels = np.unique(groups)
        delta_g = None if self.delta is None else self.delta / len(levels)      # union bound over groups
        self.marginal_ = self._fit_one(p_cal, y_cal, delta_g)
        for g in levels:
            m = groups == g
            if (y_cal[m] == 1).sum() >= self.min_each and (y_cal[m] == 0).sum() >= self.min_each:
                self.params_[g] = self._fit_one(p_cal[m], y_cal[m], delta_g)
            else:
                self.fallback_.append(str(g))                 # too few cases: use the marginal rule
        return self

    def _apply(self, p, par):
        if self.rule == "conformal":
            an, ap, rf = triage_sets(p, *par)
            return np.where(an, 0, np.where(ap, 1, 2))
        return np.where(p < par, 0, np.where(p < self.tau, 2, 1))

    def predict(self, p, groups=None):
        p = np.asarray(p, float)
        if not self.groupwise_ or groups is None:
            return self._apply(p, self.marginal_)
        groups = np.asarray(groups).astype(str)
        out = np.empty(len(p), dtype=int)
        for g in np.unique(groups):
            m = groups == g
            out[m] = self._apply(p[m], self.params_.get(g, self.marginal_))
        return out


def silent_miss(code, y):
    y = np.asarray(y).astype(int)
    return float(((np.asarray(code) == 0) & (y == 1)).sum() / max((y == 1).sum(), 1))


def reviewer_total_miss(code, y, sensitivity):
    """Total miss if a referred positive is caught only with probability `sensitivity`."""
    y = np.asarray(y).astype(int); code = np.asarray(code)
    referred = float(((code == 2) & (y == 1)).sum() / max((y == 1).sum(), 1))
    return silent_miss(code, y) + (1 - sensitivity) * referred


def combine_groups(*label_arrays):
    """Cross several label arrays into one partition, e.g. Age x Income -> '18-44|<25k'."""
    cols = [np.asarray(a).astype(str) for a in label_arrays]
    return np.array(["|".join(t) for t in zip(*cols)])


def audit(code, y, groups=None, alpha=None):
    """Per-group audit table: size, positives, silent miss, referral and auto-positive rates."""
    code = np.asarray(code); y = np.asarray(y).astype(int)
    rows = []

    def add(dim, level, m):
        d = int((y[m] == 1).sum())
        rows.append({"dimension": dim, "level": level, "n": int(m.sum()), "positives": d,
                     "silent_miss": float(((code[m] == 0) & (y[m] == 1)).sum() / max(d, 1)),
                     "referral": float((code[m] == 2).mean()), "auto_positive": float((code[m] == 1).mean())})
    add("All", "all", np.ones(len(y), bool))
    for dim, lab in (groups or {}).items():
        lab = np.asarray(lab).astype(str)
        for lvl in np.unique(lab):
            add(dim, lvl, lab == lvl)
    df = pd.DataFrame(rows)
    if alpha is not None:
        df["exceeds_alpha"] = df["silent_miss"] > alpha
    return df
