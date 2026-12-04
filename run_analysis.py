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

# (name, kind, acc1, acc2, cost, burden, access); kind "auc" uses acc1 as AUC,
# kind "bin" uses acc1 = sensitivity and acc2 = specificity. Matches Table 2.
DISEASES = {
    "Alzheimer's": [
        ("p-tau217", "bin", 0.873, 0.855, 500, 1.00, 0.80),
        ("CSF", "auc", 0.944, None, 1000, 0.20, 0.55),
        ("PET", "bin", 0.92, 1.00, 4000, 0.40, 0.30),
    ],
    "Prostate": [
        ("mpMRI", "auc", 0.90, None, 334, 0.40, 0.30),
        ("4Kscore", "auc", 0.81, None, 650, 1.00, 0.80),
        ("PHI", "auc", 0.87, None, 150, 1.00, 0.80),
        ("SelectMDx", "auc", 0.70, None, 400, 0.80, 0.55),
    ],
    "Fibrosis": [
        ("TE", "auc", 0.85, None, 60, 0.60, 0.80),
        ("MRE", "auc", 0.90, None, 197, 0.60, 0.30),
        ("ELF", "auc", 0.818, None, 250, 1.00, 0.55),
    ],
    "ACS": [
        ("CCTA", "auc", 0.96, None, 250, 0.40, 0.55),
        ("troponin", "auc", 0.86, None, 37, 0.80, 1.00),
    ],
    "PE": [
        ("D-dimer", "bin", 0.97, 0.41, 25, 1.00, 1.00),
        ("CTPA", "bin", 0.94, 0.98, 300, 0.40, 0.55),
        ("V/Q", "bin", 0.58, 0.98, 900, 0.40, 0.30),
    ],
}
NAMES = {d: [c[0] for c in cs] for d, cs in DISEASES.items()}

# Tables 6 and 7: scenario codings.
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
ACCESS_CATEGORY = {
    "p-tau217": "High", "CSF": "Moderate", "PET": "Low",
    "mpMRI": "Low", "4Kscore": "High", "PHI": "High", "SelectMDx": "Moderate",
    "TE": "High", "MRE": "Low", "ELF": "Moderate",
    "CCTA": "Moderate", "troponin": "Universal",
    "D-dimer": "Universal", "CTPA": "Moderate", "V/Q": "Low",
}
BURDEN_CATEGORY = {
    "p-tau217": "Venipuncture", "CSF": "Lumbar", "PET": "Contrast/ionizing",
    "mpMRI": "Contrast/ionizing", "4Kscore": "Venipuncture", "PHI": "Venipuncture",
    "SelectMDx": "Blood/urine",
    "TE": "Noncontrast", "MRE": "Noncontrast", "ELF": "Venipuncture",
    "CCTA": "Contrast/ionizing", "troponin": "Blood/urine",
    "D-dimer": "Venipuncture", "CTPA": "Contrast/ionizing", "V/Q": "Contrast/ionizing",
}


def R0(p, cfn=1.0, cfp=1.0):
    """No-test Bayes risk, Eq. 1."""
    return np.minimum(cfn * p, cfp * (1 - p))


def V_auc(p, auc, cfn=1.0, cfp=1.0, dscale=1.0):
    """Expected loss reduction for a continuous-score test, Eqs. 2-3."""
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
                 accuracy=None, dscale=None, fixed=None, cost_anchor=None):
    """Rows: candidates; columns: normalized [V, cost, burden, access] (Table 3).

    The diagnostic-value anchor is the maximum of V(p) for the loss ratio,
    cfn*cfp/(cfn+cfp), which equals 0.5 under equal losses. cost_max is the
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
            v = V_auc(p, a1, cfn, cfp, (dscale or {}).get(name, 1.0))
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

    # Table 4: Pareto status and top-rank feasibility at p = 0.5, equal losses.
    rows = []
    for dis in DISEASES:
        M = value_matrix(dis, 0.5)
        for i, n in enumerate(NAMES[dis]):
            rows.append([dis, n, dominated(M, i), strict_feasible(M, i), joint_feasible(M, i)])
    write("table4.csv", ["disease", "candidate", "dominated", "strictly_feasible", "jointly_feasible"], rows)

    # Table 5: switch proportion and adaptive-policy gain. P(G>0) equals the
    # switch proportion by construction and is reported here only as a check.
    rows = []
    for dis in DISEASES:
        G = adaptive_gain(dis, W)
        pos = G[G > 0]
        rows.append([dis, pct(switch_proportion(dis, W)), pct(100 * (G > 0).mean()),
                     pct(100 * (G > 0.01).mean()),
                     round(float(np.median(pos)), 5) if pos.size else 0.0,
                     round(float(np.percentile(G, 95)), 3)])
    write("table5.csv", ["disease", "switch_pct", "P_G_gt_0_pct_check", "P_G_gt_0.01_pct",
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

    # Table 8: access and burden scenarios; posterior-grid convergence.
    rows = []
    for dis in DISEASES:
        vals = []
        for b, a in [("main", "main"), ("main", "mild"), ("main", "severe"),
                     ("procedure", "main"), ("imaging", "main")]:
            bv, av = scenario_vectors(dis, b, a)
            vals.append(pct(switch_proportion(dis, W, burden=bv, access=av)))
        rows.append([dis] + vals)
    write("table8.csv", ["disease", "main", "mild_access", "severe_access",
                         "procedure_burden", "imaging_penalty"], rows)
    grid401 = np.linspace(0.02, 0.98, 401)
    write("grid401.csv", ["disease", "switch_pct_49", "switch_pct_401"],
          [[dis, round(float(switch_proportion(dis, W)), 3), round(float(switch_proportion(dis, W, grid401)), 3)]
           for dis in DISEASES])

    # Table 9: independent per-candidate cost multipliers, 200 draws each;
    # U(0.7, 1.3) and log-uniform(0.5, 2). cost_max is re-anchored per draw.
    rng = np.random.default_rng(SEED + 1)
    rows = []
    for dis in DISEASES:
        c0 = np.array([c[4] for c in DISEASES[dis]], float)
        r30 = [switch_proportion(dis, W, cost=c0 * rng.uniform(0.7, 1.3, c0.size)) for _ in range(200)]
        wide = [switch_proportion(dis, W, cost=c0 * np.exp(rng.uniform(np.log(0.5), np.log(2.0), c0.size)))
                for _ in range(200)]
        rows.append([dis, pct(min(r30)), pct(max(r30)), pct(min(wide)), pct(max(wide))])
    write("table9.csv", ["disease", "r30_min", "r30_max", "x0.5_2_min", "x0.5_2_max"], rows)

    # Table 10: loss ratios r = C_FN / C_FP.
    write("table10.csv", ["disease", "r=1", "r=2", "r=5", "r=10"],
          [[dis] + [pct(switch_proportion(dis, W, cfn=r, cfp=1.0)) for r in (1, 2, 5, 10)]
           for dis in DISEASES])

    # Table 11: Dirichlet concentration; alpha = 1 reuses W.
    Wa = {a: (W if a == 1 else np.random.default_rng(SEED).dirichlet(np.full(4, a), size=N_W))
          for a in (0.5, 1, 2, 5)}
    write("table11.csv", ["disease", "alpha=0.5", "alpha=1", "alpha=2", "alpha=5"],
          [[dis] + [pct(switch_proportion(dis, Wa[a])) for a in (0.5, 1, 2, 5)] for dis in DISEASES])

    # Table 12: amyloid PET accuracy across its exact 95% confidence intervals.
    rows = []
    for se in (0.79, 0.86, 0.92, 0.98):
        for sp in (0.83, 0.90, 0.95, 1.00):
            acc = {"PET": (se, sp)}
            M = value_matrix("Alzheimer's", 0.5, accuracy=acc)
            rows.append([se, sp, pct(switch_proportion("Alzheimer's", W, accuracy=acc))]
                        + [strict_feasible(M, i) for i in range(3)])
    write("table12.csv", ["PET_se", "PET_sp", "AD_switch_pct", "ptau217_strict",
                          "CSF_strict", "PET_strict"], rows)

    # Table 13: D-dimer specificity and CTPA sensitivity across reported CIs.
    rows = []
    for dd_sp in (0.36, 0.41, 0.46):
        for ctpa_se in (0.89, 0.94, 0.97):
            acc = {"D-dimer": (0.97, dd_sp), "CTPA": (ctpa_se, 0.98)}
            M = value_matrix("PE", 0.5, accuracy=acc)
            rows.append([dd_sp, ctpa_se, pct(switch_proportion("PE", W, accuracy=acc))]
                        + [strict_feasible(M, i) for i in range(3)])
    write("table13.csv", ["Ddimer_sp", "CTPA_se", "PE_switch_pct", "Ddimer_strict",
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
    write("csf_fixed_threshold.csv", ["loss_ratio", "AD_switch_pct", "CSF_se_sp", "CSF_strict_p0.5"],
          [[r, pct(switch_proportion("Alzheimer's", W, cfn=r, cfp=1.0, fixed=fx)), round(s, 4),
            strict_feasible(M, 1)] for r in (1, 2, 5, 10)])

    # Cost anchor at the highest cost among candidates not dominated at p = 0.5.
    rows = []
    for dis in DISEASES:
        M = value_matrix(dis, 0.5)
        keep = [c[4] for i, c in enumerate(DISEASES[dis]) if not dominated(M, i)]
        anchor = max(keep)
        rows.append([dis, anchor, pct(switch_proportion(dis, W, cost_anchor=anchor))])
    write("cost_anchor.csv", ["disease", "cost_anchor", "switch_pct"], rows)


if __name__ == "__main__":
    main()
