#!/usr/bin/env python3
"""
Reproduces the computed tables and in-text quantities of
"When Does the Preferred Second Diagnostic Test Depend on Residual Uncertainty?
A Multi-Criteria Analysis Across Five Clinical Decisions".

Usage: python run_analysis.py      (writes CSV files to ./output)
"""
import csv
import os

import numpy as np
from scipy.optimize import linprog
from scipy.stats import norm

SEED = 20260914
OUTDIR = "output"
PGRID = np.linspace(0.02, 0.98, 49)
N_W = 200_000

HERE = os.path.dirname(os.path.abspath(__file__))
# Burden labels in input_data.csv mapped to the scenario tiers of Table 8.
BURDEN_TIER = {"Venipuncture": "Venipuncture", "Noncontrast imaging": "Noncontrast",
               "Contrast or ionizing": "Contrast/ionizing", "Lumbar puncture": "Lumbar",
               "Blood protocol": "Blood/urine", "Urine post-DRE": "Blood/urine"}


def load_inputs(path=os.path.join(HERE, "input_data.csv")):
    """Reads Table 3 from input_data.csv.

    Returns {disease: [(id, kind, acc1, acc2, cost, burden, access)]} where kind
    "auc" uses acc1 as AUC and kind "bin" uses acc1 = sensitivity and
    acc2 = specificity, plus the burden and access category of each candidate.
    """
    diseases, burden_cat, access_cat = {}, {}, {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["representation"].startswith("AUC"):
                kind, a1, a2 = "auc", float(r["accuracy_1"]), None
            else:
                kind = "bin"
                a1 = float(r["accuracy_1"].split("=")[1])
                a2 = float(r["accuracy_2"].split("=")[1])
            diseases.setdefault(r["disease"], []).append(
                (r["id"], kind, a1, a2, float(r["cost_usd"]), float(r["burden_value"]),
                 float(r["access_value"])))
            burden_cat[r["id"]] = BURDEN_TIER[r["burden_category"]]
            access_cat[r["id"]] = r["access_category"]
    return diseases, burden_cat, access_cat


DISEASES, BURDEN_CATEGORY, ACCESS_CATEGORY = load_inputs()
NAMES = {d: [c[0] for c in cs] for d, cs in DISEASES.items()}

# Tables 7 and 8: scenario codings.
ACCESS_SCENARIOS = {
    "main": {"Universal": 1.00, "High": 0.80, "Moderate": 0.55, "Low": 0.30},
    "mild": {"Universal": 1.00, "High": 0.85, "Moderate": 0.70, "Low": 0.55},
    "severe": {"Universal": 1.00, "High": 0.75, "Moderate": 0.40, "Low": 0.10},
}
BURDEN_SCENARIOS = {
    "main": {"Venipuncture": 1.00, "Noncontrast": 0.60, "Contrast/ionizing": 0.40,
             "Lumbar": 0.20, "Blood/urine": 0.80},
    "procedure": {"Venipuncture": 1.00, "Noncontrast": 0.65, "Contrast/ionizing": 0.55,
                  "Lumbar": 0.05, "Blood/urine": 0.85},
    "imaging": {"Venipuncture": 1.00, "Noncontrast": 0.55, "Contrast/ionizing": 0.25,
                  "Lumbar": 0.30, "Blood/urine": 0.90},
}
def R0(p, cfn=1.0, cfp=1.0):
    """No-test Bayes risk, Eq. 1."""
    return np.minimum(cfn * p, cfp * (1 - p))


_X = np.linspace(-12, 16, 6001)


def V_auc(p, auc, cfn=1.0, cfp=1.0, dscale=1.0, sigma=1.0):
    """Expected loss reduction for a continuous-score test, Eqs. 2-3.

    sigma is the standard deviation of diseased scores relative to
    non-diseased scores; sigma = 1 is the equal-variance model. For sigma != 1
    the AUC is held fixed and the Bayes risk is integrated numerically, because
    the likelihood ratio is then not monotone in the score.
    """
    if sigma != 1.0:
        mu = norm.ppf(auc) * np.sqrt(1 + sigma ** 2) * dscale
        f0, f1 = norm.pdf(_X), norm.pdf(_X, mu, sigma)
        q = np.atleast_1d(p)
        R1 = np.array([np.minimum(cfn * v * f1, cfp * (1 - v) * f0).sum() for v in q]) * (_X[1] - _X[0])
        out = R0(q, cfn, cfp) - R1
        return out if np.ndim(p) else float(out[0])
    d = np.sqrt(2) * norm.ppf(auc) * dscale
    t = np.log(cfp * (1 - p) / (cfn * p)) / d + d / 2
    R1 = cfn * p * norm.cdf(t - d) + cfp * (1 - p) * (1 - norm.cdf(t))
    return R0(p, cfn, cfp) - R1


def V_bin(p, se, sp, cfn=1.0, cfp=1.0):
    """Expected loss reduction for a fixed-threshold test, Eqs. 2 and 4."""
    R1 = (np.minimum(cfn * p * se, cfp * (1 - p) * (1 - sp))
          + np.minimum(cfn * p * (1 - se), cfp * (1 - p) * sp))
    return R0(p, cfn, cfp) - R1


def value_matrix(disease, p, cfn=1.0, cfp=1.0, cost=None, burden=None, access=None,
                 accuracy=None, dscale=None, fixed=None, cost_anchor=None, sigma=1.0):
    """Rows: candidates; columns: normalized [V, cost, burden, access] (Table 4).

    The diagnostic-value anchor is the maximum attainable loss reduction, that
    of a perfect test, cfn*cfp/(cfn+cfp), which equals 0.5 under equal losses. cost_max is the
    highest candidate cost in the problem unless cost_anchor is given, in which
    case normalized cost is floored at 0. fixed maps a candidate name to a
    (sensitivity, specificity) pair that replaces its AUC representation.
    """
    cands = DISEASES[disease]
    vmax = cfn * cfp / (cfn + cfp)
    costs = np.array(cost if cost is not None else [c[4] for c in cands], float)
    cmax = cost_anchor if cost_anchor is not None else costs.max()
    rows = []
    for i, (name, kind, a1, a2, _c, b0, ac0) in enumerate(cands):
        if accuracy and name in accuracy:
            a1, a2 = accuracy[name]
        if fixed and name in fixed:
            kind, (a1, a2) = "bin", fixed[name]
        if kind == "bin":
            v = V_bin(p, a1, a2, cfn, cfp)
        else:
            v = V_auc(p, a1, cfn, cfp, (dscale or {}).get(name, 1.0), sigma)
        rows.append([v / vmax, max(1 - costs[i] / cmax, 0.0),
                     burden[i] if burden is not None else b0,
                     access[i] if access is not None else ac0])
    return np.array(rows)


def winners(disease, W, grid=PGRID, **kw):
    return np.stack([np.argmax(W @ value_matrix(disease, p, **kw).T, axis=1) for p in grid])


def switch_proportion(disease, W, grid=PGRID, **kw):
    S = winners(disease, W, grid, **kw)
    return 100 * (S != S[0]).any(axis=0).mean()


def adaptive_gain(disease, W, **kw):
    """G(w), Eq. 11, over the equally weighted posterior grid."""
    U = np.stack([W @ value_matrix(disease, p, **kw).T for p in PGRID])
    return U.max(axis=2).mean(axis=0) - U.mean(axis=0).max(axis=1)


def strict_feasible(M, i, tol=1e-9):
    n, k = M.shape
    A = [np.append(-(M[i] - M[j]), 1.0) for j in range(n) if j != i]
    A_eq = np.zeros((1, k + 1)); A_eq[0, :k] = 1.0
    c = np.zeros(k + 1); c[-1] = -1.0
    r = linprog(c, A_ub=np.array(A), b_ub=np.zeros(n - 1), A_eq=A_eq, b_eq=[1],
                bounds=[(0, 1)] * k + [(None, None)], method="highs")
    return bool(r.status == 0 and -r.fun > tol)


def joint_feasible(M, i):
    n, k = M.shape
    A = [M[j] - M[i] for j in range(n) if j != i]
    r = linprog(np.zeros(k), A_ub=np.array(A), b_ub=np.zeros(n - 1),
                A_eq=np.ones((1, k)), b_eq=[1.0], bounds=[(0, 1)] * k, method="highs")
    return bool(r.status == 0)


def dominated(M, i):
    return any(np.all(M[j] >= M[i] - 1e-12) and np.any(M[j] > M[i] + 1e-12)
               for j in range(M.shape[0]) if j != i)


def scenario_vectors(disease, burden="main", access="main"):
    names = NAMES[disease]
    return ([BURDEN_SCENARIOS[burden][BURDEN_CATEGORY[n]] for n in names],
            [ACCESS_SCENARIOS[access][ACCESS_CATEGORY[n]] for n in names])


def write(name, header, rows):
    with open(os.path.join(OUTDIR, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print("wrote", name)


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    W = np.random.default_rng(SEED).dirichlet(np.ones(4), size=N_W)
    np.save(os.path.join(OUTDIR, "W_MAIN.npy"), W)
    pct = lambda x: round(float(x), 2)

    # Table 5: Pareto status and top-rank feasibility at p = 0.5, equal losses.
    rows = []
    for dis in DISEASES:
        M = value_matrix(dis, 0.5)
        for i, n in enumerate(NAMES[dis]):
            rows.append([dis, n, dominated(M, i), strict_feasible(M, i), joint_feasible(M, i)])
    write("table5.csv", ["disease", "candidate", "dominated", "strictly_feasible", "jointly_feasible"], rows)

    # Table 6: switch proportion and adaptive-policy gain. P(G>0) equals the
    # switch proportion by construction and is reported here only as a check.
    rows = []
    for dis in DISEASES:
        G = adaptive_gain(dis, W)
        pos = G[G > 0]
        rows.append([dis, pct(switch_proportion(dis, W)), pct(100 * (G > 0).mean()),
                     pct(100 * (G > 0.01).mean()),
                     round(float(np.median(pos)), 5) if pos.size else 0.0,
                     round(float(np.percentile(G, 95)), 3)])
    write("table6.csv", ["disease", "switch_pct", "P_G_gt_0_pct_check", "P_G_gt_0.01_pct",
                         "median_G_given_G_gt_0", "pct95_G"], rows)

    # Rank acceptability by posterior value (Sec. 4 context statements).
    ps = [0.02, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.98]
    rows = []
    for dis in DISEASES:
        S = winners(dis, W, np.array(ps))
        for k, p in enumerate(ps):
            for i, n in enumerate(NAMES[dis]):
                rows.append([dis, p, n, pct(100 * (S[k] == i).mean())])
    S = winners("Fibrosis", W, np.array([0.5]))[0]
    elf = W[S == NAMES["Fibrosis"].index("ELF")]
    rows.append(["Fibrosis", 0.5, "ELF median weights [V,C,B,A]",
                 " ".join(f"{x:.3f}" for x in np.median(elf, axis=0))])
    write("rank_acceptability.csv", ["disease", "p", "candidate", "top_rank_pct"], rows)

    # Table 9: access and burden scenarios; posterior-grid convergence.
    rows = []
    for dis in DISEASES:
        vals = []
        for b, a in [("main", "main"), ("main", "mild"), ("main", "severe"),
                     ("procedure", "main"), ("imaging", "main")]:
            bv, av = scenario_vectors(dis, b, a)
            vals.append(pct(switch_proportion(dis, W, burden=bv, access=av)))
        rows.append([dis] + vals)
    write("table9.csv", ["disease", "main", "mild_access", "severe_access",
                         "procedure_burden", "imaging_penalty"], rows)
    grid401 = np.linspace(0.02, 0.98, 401)
    write("grid401.csv", ["disease", "switch_pct_49", "switch_pct_401"],
          [[dis, round(float(switch_proportion(dis, W)), 3), round(float(switch_proportion(dis, W, grid401)), 3)]
           for dis in DISEASES])

    # Table 10: independent per-candidate cost multipliers, 200 draws each;
    # U(0.7, 1.3) and log-uniform(0.5, 2). cost_max is re-anchored per draw.
    rng = np.random.default_rng(SEED + 1)
    rows = []
    for dis in DISEASES:
        c0 = np.array([c[4] for c in DISEASES[dis]], float)
        r30 = [switch_proportion(dis, W, cost=c0 * rng.uniform(0.7, 1.3, c0.size)) for _ in range(200)]
        wide = [switch_proportion(dis, W, cost=c0 * np.exp(rng.uniform(np.log(0.5), np.log(2.0), c0.size)))
                for _ in range(200)]
        rows.append([dis, pct(min(r30)), pct(max(r30)), pct(min(wide)), pct(max(wide))])
    write("table10.csv", ["disease", "r30_min", "r30_max", "x0.5_2_min", "x0.5_2_max"], rows)

    # Table 11: loss ratios r = C_FN / C_FP.
    write("table11.csv", ["disease", "r=1", "r=2", "r=5", "r=10"],
          [[dis] + [pct(switch_proportion(dis, W, cfn=r, cfp=1.0)) for r in (1, 2, 5, 10)]
           for dis in DISEASES])

    # Table 12: Dirichlet concentration; alpha = 1 reuses W.
    Wa = {a: (W if a == 1 else np.random.default_rng(SEED).dirichlet(np.full(4, a), size=N_W))
          for a in (0.5, 1, 2, 5)}
    write("table12.csv", ["disease", "alpha=0.5", "alpha=1", "alpha=2", "alpha=5"],
          [[dis] + [pct(switch_proportion(dis, Wa[a])) for a in (0.5, 1, 2, 5)] for dis in DISEASES])

    # Table 13: amyloid PET accuracy across its exact 95% confidence intervals.
    rows = []
    for se in (0.79, 0.86, 0.92, 0.98):
        for sp in (0.83, 0.90, 0.95, 1.00):
            acc = {"PET": (se, sp)}
            M = value_matrix("Alzheimer's", 0.5, accuracy=acc)
            rows.append([se, sp, pct(switch_proportion("Alzheimer's", W, accuracy=acc))]
                        + [strict_feasible(M, i) for i in range(3)])
    write("table13.csv", ["PET_se", "PET_sp", "AD_switch_pct", "ptau217_strict",
                          "CSF_strict", "PET_strict"], rows)

    # Table 14: D-dimer specificity and CTPA sensitivity across reported CIs.
    rows = []
    for dd_sp in (0.36, 0.41, 0.46):
        for ctpa_se in (0.89, 0.94, 0.97):
            acc = {"D-dimer": (0.97, dd_sp), "CTPA": (ctpa_se, 0.98)}
            M = value_matrix("PE", 0.5, accuracy=acc)
            rows.append([dd_sp, ctpa_se, pct(switch_proportion("PE", W, accuracy=acc))]
                        + [strict_feasible(M, i) for i in range(3)])
    write("table14.csv", ["Ddimer_sp", "CTPA_se", "PE_switch_pct", "Ddimer_strict",
                          "CTPA_strict", "VQ_strict"], rows)

    # Conditional-dependence shrinkage in prostate cancer (Sec. 3.3).
    rows = []
    for f in (1.0, 0.75, 0.5):
        ds = {"4Kscore": f, "PHI": f, "SelectMDx": f}
        M = value_matrix("Prostate", 0.5, dscale=ds)
        S = winners("Prostate", W, np.array([0.5]), dscale=ds)[0]
        rows.append([f, pct(switch_proportion("Prostate", W, dscale=ds)),
                     pct(100 * (S == NAMES["Prostate"].index("PHI")).mean())]
                    + [strict_feasible(M, i) for i in range(4)])
    write("prostate_shrinkage.csv", ["d_scale", "switch_pct", "PHI_top_rank_pct_p0.5",
                                     "mpMRI_strict", "4Kscore_strict", "PHI_strict",
                                     "SelectMDx_strict"], rows)

    # CSF represented by its equal-loss operating point at p = 0.5 (Sec. 3.3).
    s = float(norm.cdf(np.sqrt(2) * norm.ppf(0.944) / 2))
    fx = {"CSF": (s, s)}
    M = value_matrix("Alzheimer's", 0.5, fixed=fx)
    write("csf_fixed_threshold.csv", ["loss_ratio", "AD_switch_pct", "CSF_se_sp", "ptau217_strict_p0.5",
                                      "CSF_strict_p0.5", "PET_strict_p0.5", "CSF_joint_p0.5"],
          [[r, pct(switch_proportion("Alzheimer's", W, cfn=r, cfp=1.0, fixed=fx)), round(s, 4)]
           + [strict_feasible(M, i) for i in range(3)] + [joint_feasible(M, 1)] for r in (1, 2, 5, 10)])

    # Cost anchor at the highest cost among candidates not dominated at p = 0.5.
    rows = []
    for dis in DISEASES:
        M = value_matrix(dis, 0.5)
        keep = [c[4] for i, c in enumerate(DISEASES[dis]) if not dominated(M, i)]
        anchor = max(keep)
        rows.append([dis, anchor, pct(switch_proportion(dis, W, cost_anchor=anchor))])
    write("cost_anchor.csv", ["disease", "cost_anchor", "switch_pct"], rows)

    # Sourced rather than scenario costs for transient elastography and CCTA.
    write("sourced_costs.csv", ["disease", "costs", "switch_pct"],
          [[dis, " ".join(str(v) for v in c), pct(switch_proportion(dis, W, cost=c))]
           for dis, c in [("Fibrosis", [39.12, 197, 250]), ("ACS", [303, 37])]])

    # Posterior range: 0.3 to 0.7, and grid points where the best candidate's
    # normalized expected loss reduction is at least 0.1, 0.2 or 0.3.
    rows = []
    for dis in DISEASES:
        S = winners(dis, W)
        mid = (PGRID > 0.3 - 1e-9) & (PGRID < 0.7 + 1e-9)
        best = np.array([value_matrix(dis, p)[:, 0].max() for p in PGRID])
        sw = lambda m: pct(100 * (S[m] != S[m][0]).any(axis=0).mean())
        rows.append([dis, sw(mid)] + [sw(best >= t) for t in (0.1, 0.2, 0.3)])
    write("posterior_range.csv", ["disease", "p_0.3_to_0.7", "best_v_ge_0.1",
                                  "best_v_ge_0.2", "best_v_ge_0.3"], rows)

    # No-test comparator: V = 0, cost 0, burden and access 1.
    rows = []
    for dis in DISEASES:
        U = np.stack([W @ value_matrix(dis, p).T for p in PGRID])
        nt = W[:, 1:].sum(axis=1)
        rows.append([dis, pct(100 * (nt > U[24].max(axis=1)).mean())])
    write("no_test.csv", ["disease", "no_test_first_at_p0.5_pct"], rows)

    # Diagnostic component of the adaptive policy among switching weight
    # vectors: misclassifications avoided per 100 patients under equal losses,
    # averaged over the posterior grid, against the best fixed choice. The
    # medians are also computed for five further weight samples.
    def diag_gain(dis, Wx):
        U = np.stack([Wx @ value_matrix(dis, p).T for p in PGRID])
        S = U.argmax(axis=2)
        fixed_choice = U.mean(axis=0).argmax(axis=1)
        Vr = np.stack([value_matrix(dis, p)[:, 0] * 0.5 for p in PGRID])
        k = np.arange(len(PGRID))[:, None]
        gain = 100 * (Vr[k, S].mean(axis=0) - Vr[:, fixed_choice].mean(axis=0))
        return gain[(S != S[0]).any(axis=0)]

    extra = [np.random.default_rng(SEED + 100 + i).dirichlet(np.ones(4), size=N_W) for i in range(1, 6)]
    rows = []
    for dis in DISEASES:
        g = diag_gain(dis, W)
        q = np.percentile(g, [25, 50, 75])
        rows.append([dis, round(float(q[1]), 2), round(float(q[0]), 2), round(float(q[2]), 2),
                     round(float(g.min()), 2), round(float(g.max()), 2), pct(100 * (g < 0).mean())]
                    + [round(float(np.median(diag_gain(dis, Wx))), 2) for Wx in extra])
    write("diagnostic_gain.csv", ["disease", "median_per100", "q25", "q75", "min", "max", "negative_pct"]
          + [f"median_seed_{SEED + 100 + i}" for i in range(1, 6)], rows)

    # Range of w_V over which each candidate can rank first at p = 0.5 (ties allowed).
    rows = []
    for dis in DISEASES:
        M = value_matrix(dis, 0.5)
        n = M.shape[0]
        for i, name in enumerate(NAMES[dis]):
            A = np.array([M[j] - M[i] for j in range(n) if j != i])
            lim = []
            for sgn in (1, -1):
                r = linprog([sgn, 0, 0, 0], A_ub=A, b_ub=np.zeros(n - 1), A_eq=np.ones((1, 4)), b_eq=[1],
                            bounds=[(0, 1)] * 4, method="highs")
                lim.append(round(abs(r.fun), 3) if r.status == 0 else "infeasible")
            rows.append([dis, name] + lim)
    write("weight_thresholds.csv", ["disease", "candidate", "min_wV", "max_wV"], rows)

    # Unequal-variance binormal ROC curves with the AUC held fixed.
    rows = []
    for sg in (0.7, 1.4):
        for dis in DISEASES:
            M = value_matrix(dis, 0.5, sigma=sg)
            rows.append([sg, dis, pct(switch_proportion(dis, W, sigma=sg))]
                        + [strict_feasible(M, i) for i in range(M.shape[0])])
    write("unequal_variance.csv", ["sigma", "disease", "switch_pct", "strict_feasibility"], rows)

    # Lower CTPA accuracy (possible incorporation bias in the reference standard).
    rows = []
    for se, sp in [(0.89, 0.97), (0.85, 0.95), (0.80, 0.93)]:
        acc = {"CTPA": (se, sp)}
        M = value_matrix("PE", 0.5, accuracy=acc)
        rows.append([se, sp, pct(switch_proportion("PE", W, accuracy=acc))]
                    + [strict_feasible(M, i) for i in range(3)])
    write("ctpa_accuracy.csv", ["CTPA_se", "CTPA_sp", "PE_switch_pct", "Ddimer_strict", "CTPA_strict",
                                "VQ_strict"], rows)

    # Separate shrinkage for the PSA-based assays and the urine assay.
    rows = []
    for label, ds in [("PSA-based x0.5", {"4Kscore": 0.5, "PHI": 0.5}), ("urine x0.5", {"SelectMDx": 0.5})]:
        rows.append([label, pct(switch_proportion("Prostate", W, dscale=ds))])
    write("prostate_separate_shrinkage.csv", ["scenario", "switch_pct"], rows)

    # Appendix Table A4: weight composition where G > 0.01.
    rows = []
    for dis in DISEASES:
        G = adaptive_gain(dis, W)
        S = W[G > 0.01]
        q = lambda x: " ".join(f"{v:.3f}" for v in np.percentile(S, x, axis=0)) if len(S) else "-"
        rows.append([dis, pct(100 * (G > 0.01).mean()), q(50), q(25), q(75)])
    write("tableA4.csv", ["disease", "share_G_gt_0.01", "median_VCBA", "q25_VCBA", "q75_VCBA"], rows)


if __name__ == "__main__":
    main()
