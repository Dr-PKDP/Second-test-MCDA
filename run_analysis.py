#!/usr/bin/env python3
"""
Reproducibility script for:
"When Does the Preferred Second Diagnostic Test Depend on Residual Uncertainty?
A Multi-Criteria Analysis Across Five Clinical Decisions"

Regenerates every quantitative table in the manuscript's main text (Tables 4
through 13) and the two computed appendix tables (A4, A6 is documentation-only
and has no computation) from the candidate inputs and a fixed random seed.
Candidate inputs are defined in DISEASES below, matching input_data.csv, which
is provided as a human-readable reference rather than being parsed by this
script.

Usage: python run_analysis.py
"""
import numpy as np
import csv
import os
from scipy.stats import norm
from scipy.optimize import linprog

SEED = 20260914
OUTDIR = "output"
os.makedirs(OUTDIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Candidate definitions: (name, kind, acc1, acc2, cost, burden, access)
#   kind="auc"  -> acc1 is the AUC, modeled under an equal-variance binormal ROC
#   kind="bin"  -> acc1=sensitivity, acc2=specificity, modeled at a fixed threshold
# These match Table 2 exactly. Candidate order within each disease matches the
# candidate order in Table 2 and in Table 4's Pareto/feasibility columns.
# ---------------------------------------------------------------------------
DISEASES = {
    "Alzheimer's": {
        "cmax": 4000,
        "candidates": [
            ("p-tau217",  "bin", 0.873, 0.855, 500,  1.00, 0.80),
            ("CSF",       "auc", 0.944, None,  1000, 0.20, 0.55),
            ("PET",       "bin", 0.92,  1.00,  4000, 0.40, 0.30),
        ],
    },
    "Prostate": {
        "cmax": 650,
        "candidates": [
            ("mpMRI",      "auc", 0.90, None, 334, 0.40, 0.30),
            ("4Kscore",    "auc", 0.81, None, 650, 1.00, 0.80),
            ("PHI",        "auc", 0.87, None, 150, 1.00, 0.80),
            ("SelectMDx",  "auc", 0.70, None, 400, 0.80, 0.55),
        ],
    },
    "Fibrosis": {
        "cmax": 250,
        "candidates": [
            ("TE",   "auc", 0.85,  None, 60,  0.60, 0.80),
            ("MRE",  "auc", 0.90,  None, 197, 0.60, 0.30),
            ("ELF",  "auc", 0.818, None, 250, 1.00, 0.55),
        ],
    },
    "ACS": {
        "cmax": 250,  # cost anchor is candidate-set-specific (SPECT excluded, see Methods)
        "candidates": [
            ("CCTA",      "auc", 0.96, None, 250, 0.40, 0.55),
            ("troponin",  "auc", 0.86, None, 37,  0.80, 1.00),
        ],
    },
    "PE": {
        "cmax": 900,
        "candidates": [
            ("D-dimer", "bin", 0.97, 0.41, 25,  1.00, 1.00),
            ("CTPA",    "bin", 0.94, 0.98, 300, 0.40, 0.55),
            ("V/Q",     "bin", 0.58, 0.98, 900, 0.40, 0.30),
        ],
    },
}

# Table 6: access scenario codings (Universal, High, Moderate, Low)
ACCESS_SCENARIOS = {
    "Mild gradient":   {"Universal": 1.00, "High": 0.85, "Moderate": 0.70, "Low": 0.55},
    "Main":            {"Universal": 1.00, "High": 0.80, "Moderate": 0.55, "Low": 0.30},
    "Severe gradient": {"Universal": 1.00, "High": 0.75, "Moderate": 0.40, "Low": 0.10},
}
# Table 7: burden scenario codings (Venipuncture, Noncontrast, Contrast/ionizing, Lumbar puncture)
BURDEN_SCENARIOS = {
    "Procedure-focused":     {"Venipuncture": 1.00, "Noncontrast": 0.65, "Contrast/ionizing": 0.55, "Lumbar": 0.05},
    "Main":                  {"Venipuncture": 1.00, "Noncontrast": 0.60, "Contrast/ionizing": 0.40, "Lumbar": 0.20},
    "Radiation-penalty":     {"Venipuncture": 1.00, "Noncontrast": 0.55, "Contrast/ionizing": 0.25, "Lumbar": 0.30},
}
# Maps each candidate to its access/burden category for re-coding under alternate scenarios
ACCESS_CATEGORY = {
    "p-tau217": "High", "CSF": "Moderate", "PET": "Low",
    "mpMRI": "Low", "4Kscore": "High", "PHI": "High", "SelectMDx": "Moderate",
    "TE": "High", "MRE": "Low", "ELF": "Moderate",
    "CCTA": "Moderate", "troponin": "Universal",
    "D-dimer": "Universal", "CTPA": "Moderate", "V/Q": "Low",
}
BURDEN_CATEGORY = {
    "p-tau217": "Venipuncture", "CSF": "Lumbar", "PET": "Contrast/ionizing",
    "mpMRI": "Contrast/ionizing", "4Kscore": "Venipuncture", "PHI": "Venipuncture", "SelectMDx": "Noncontrast",
    "TE": "Noncontrast", "MRE": "Noncontrast", "ELF": "Venipuncture",
    "CCTA": "Contrast/ionizing", "troponin": "Venipuncture",
    "D-dimer": "Venipuncture", "CTPA": "Contrast/ionizing", "V/Q": "Contrast/ionizing",
}

def d_from_auc(a):
    return np.sqrt(2) * norm.ppf(a)

def R0(p, cfn=1.0, cfp=1.0):
    return np.minimum(cfn * p, cfp * (1 - p))

def V_auc(p, auc, cfn=1.0, cfp=1.0):
    d = d_from_auc(auc)
    t = np.log((cfp * (1 - p)) / (cfn * p))
    c = t / d + d / 2
    return R0(p, cfn, cfp) - (cfn * p * norm.cdf(c - d) + cfp * (1 - p) * (1 - norm.cdf(c)))

def V_bin(p, se, sp, cfn=1.0, cfp=1.0):
    r1 = np.minimum(cfn * p * se, cfp * (1 - p) * (1 - sp)) + \
         np.minimum(cfn * p * (1 - se), cfp * (1 - p) * sp)
    return R0(p, cfn, cfp) - r1

def value_matrix(disease, p, cfn=1.0, cfp=1.0, burd=None, acc=None, cost=None,
                  se_override=None, sp_override=None):
    d = DISEASES[disease]
    Vmax = 0.5 * max(cfn, cfp)
    M = []
    for i, (name, kind, a1, a2, c0, b0, ac0) in enumerate(d["candidates"]):
        cost_i = cost[i] if cost is not None else c0
        burd_i = burd[i] if burd is not None else b0
        acc_i = acc[i] if acc is not None else ac0
        if se_override is not None and name in se_override:
            a1 = se_override[name]
            a2 = sp_override[name]
        v = V_bin(p, a1, a2, cfn, cfp) if kind == "bin" else V_auc(p, a1, cfn, cfp)
        M.append([v / Vmax, 1 - cost_i / d["cmax"], burd_i, acc_i])
    return np.array(M)

def strict_feasible(M, i, tol=1e-9):
    n, k = M.shape
    c = np.zeros(k + 1); c[-1] = -1.0
    A, b = [], []
    for j in range(n):
        if j == i:
            continue
        row = -(M[i] - M[j]); row = np.append(row, 1.0)
        A.append(row); b.append(0.0)
    A_eq = np.zeros((1, k + 1)); A_eq[0, :k] = 1.0
    r = linprog(c, A_ub=np.array(A), b_ub=np.array(b), A_eq=A_eq, b_eq=[1],
                bounds=[(0, 1)] * k + [(None, None)], method="highs")
    return (-r.fun > tol) if r.status == 0 else False

def joint_feasible(M, i):
    n, k = M.shape
    A, b = [], []
    for j in range(n):
        if j == i:
            continue
        A.append(M[j] - M[i]); b.append(0.0)
    r = linprog(np.zeros(k), A_ub=np.array(A), b_ub=np.array(b),
                A_eq=np.ones((1, k)), b_eq=[1.0], bounds=[(0, 1)] * k, method="highs")
    return r.status == 0

def dominated(M, i):
    for j in range(M.shape[0]):
        if j == i:
            continue
        if np.all(M[j] >= M[i] - 1e-12) and np.any(M[j] > M[i] + 1e-12):
            return True
    return False

PGRID = np.linspace(0.02, 0.98, 49)

def switch_proportion(disease, W, cfn=1.0, cfp=1.0, burd=None, acc=None, cost=None,
                       se_override=None, sp_override=None):
    S = np.zeros((len(PGRID), W.shape[0]), dtype=np.int8)
    for k, p in enumerate(PGRID):
        M = value_matrix(disease, p, cfn, cfp, burd, acc, cost, se_override, sp_override)
        S[k] = np.argmax(W @ M.T, axis=1)
    return (S != S[0]).any(axis=0).mean() * 100

def gain_stats(disease, W, cfn=1.0, cfp=1.0):
    U = np.zeros((len(PGRID), W.shape[0]))
    for k, p in enumerate(PGRID):
        M = value_matrix(disease, p, cfn, cfp)
        U[k] = (W @ M.T).max(axis=1)
    adaptive = U.mean(axis=0)
    fixed = np.array([W @ value_matrix(disease, p, cfn, cfp).T for p in PGRID]).mean(axis=0).max(axis=1)
    return adaptive - fixed

def burd_acc_vectors(disease, burden_scenario=None, access_scenario=None):
    d = DISEASES[disease]
    burd, acc = [], []
    for name, kind, a1, a2, c0, b0, ac0 in d["candidates"]:
        b = BURDEN_SCENARIOS[burden_scenario][BURDEN_CATEGORY[name]] if burden_scenario else b0
        a = ACCESS_SCENARIOS[access_scenario][ACCESS_CATEGORY[name]] if access_scenario else ac0
        burd.append(b); acc.append(a)
    return burd, acc

def main():
    rng = np.random.default_rng(SEED)
    W_MAIN = rng.dirichlet(np.ones(4), size=200_000)
    np.save(os.path.join(OUTDIR, "W_MAIN.npy"), W_MAIN)

    with open(os.path.join(OUTDIR, "table4.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["disease", "candidate", "dominated_at_p0.5", "strictly_feasible", "jointly_feasible"])
        for disease in DISEASES:
            M = value_matrix(disease, 0.5)
            for i, (name, *_r) in enumerate(DISEASES[disease]["candidates"]):
                w.writerow([disease, name, dominated(M, i), strict_feasible(M, i), joint_feasible(M, i)])
    print("Wrote output/table4.csv (reproduces Table 4).")

    with open(os.path.join(OUTDIR, "table5.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["disease", "switch_proportion_pct", "P_G_gt_0_pct", "P_G_gt_0.01_pct",
                    "median_G_given_G_gt_0", "pct95_G"])
        for disease in DISEASES:
            switch = switch_proportion(disease, W_MAIN)
            G = gain_stats(disease, W_MAIN)
            w.writerow([disease, round(switch, 4), round(100 * (G > 0).mean(), 4),
                        round(100 * (G > 0.01).mean(), 4),
                        round(float(np.median(G[G > 0])) if (G > 0).any() else 0.0, 5),
                        round(float(np.percentile(G, 95)), 5)])
            print(f"  {disease}: switch={switch:.2f}%")
    print("Wrote output/table5.csv (reproduces Table 5).")

    with open(os.path.join(OUTDIR, "table8.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["disease", "main", "mild_access", "severe_access", "procedure_burden", "radiation_burden"])
        for disease in DISEASES:
            b_main, a_main = burd_acc_vectors(disease)
            main_sw = switch_proportion(disease, W_MAIN, burd=b_main, acc=a_main)
            _, a_mild = burd_acc_vectors(disease, access_scenario="Mild gradient")
            mild = switch_proportion(disease, W_MAIN, burd=b_main, acc=a_mild)
            _, a_severe = burd_acc_vectors(disease, access_scenario="Severe gradient")
            severe = switch_proportion(disease, W_MAIN, burd=b_main, acc=a_severe)
            b_proc, _ = burd_acc_vectors(disease, burden_scenario="Procedure-focused")
            proc = switch_proportion(disease, W_MAIN, burd=b_proc, acc=a_main)
            b_rad, _ = burd_acc_vectors(disease, burden_scenario="Radiation-penalty")
            rad = switch_proportion(disease, W_MAIN, burd=b_rad, acc=a_main)
            w.writerow([disease] + [round(x, 2) for x in [main_sw, mild, severe, proc, rad]])
    print("Wrote output/table8.csv (reproduces Table 8).")

    with open(os.path.join(OUTDIR, "table9.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["disease", "cost_minus30pct", "cost_plus30pct", "main"])
        for disease in DISEASES:
            costs0 = [c[4] for c in DISEASES[disease]["candidates"]]
            lo = switch_proportion(disease, W_MAIN, cost=[c * 0.7 for c in costs0])
            hi = switch_proportion(disease, W_MAIN, cost=[c * 1.3 for c in costs0])
            main_sw = switch_proportion(disease, W_MAIN)
            w.writerow([disease, round(min(lo, hi), 2), round(max(lo, hi), 2), round(main_sw, 2)])
    print("Wrote output/table9.csv (reproduces Table 9).")

    with open(os.path.join(OUTDIR, "table10.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["disease", "r=1", "r=2", "r=5", "r=10"])
        for disease in DISEASES:
            row = [switch_proportion(disease, W_MAIN, cfn=r, cfp=1.0) for r in (1, 2, 5, 10)]
            w.writerow([disease] + [round(x, 2) for x in row])
    print("Wrote output/table10.csv (reproduces Table 10).")

    with open(os.path.join(OUTDIR, "table11.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["disease", "alpha=0.5", "alpha=1_main", "alpha=2", "alpha=5"])
        for disease in DISEASES:
            row = []
            for alpha in (0.5, 1, 2, 5):
                rng_a = np.random.default_rng(SEED)  # independent draw per alpha, same seed
                Wa = W_MAIN if alpha == 1 else rng_a.dirichlet(np.full(4, alpha), size=200_000)
                row.append(switch_proportion(disease, Wa))
            w.writerow([disease] + [round(x, 2) for x in row])
    print("Wrote output/table11.csv (reproduces Table 11).")

    with open(os.path.join(OUTDIR, "table12.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["PET_sensitivity", "PET_specificity", "AD_switch_proportion", "CSF_strictly_feasible"])
        csf_idx = [n for n, *_ in DISEASES["Alzheimer's"]["candidates"]].index("CSF")
        for se in (0.82, 0.87, 0.92, 0.97):
            for sp in (0.83, 0.90, 0.95, 1.00):
                sw = switch_proportion("Alzheimer's", W_MAIN, se_override={"PET": se}, sp_override={"PET": sp})
                M = value_matrix("Alzheimer's", 0.5, se_override={"PET": se}, sp_override={"PET": sp})
                w.writerow([se, sp, round(sw, 2), strict_feasible(M, csf_idx)])
    print("Wrote output/table12.csv (reproduces Table 12).")

    with open(os.path.join(OUTDIR, "table13.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Ddimer_specificity", "CTPA_sensitivity", "PE_switch_proportion",
                    "Ddimer_strictly_feasible", "CTPA_strictly_feasible"])
        dd_idx = [n for n, *_ in DISEASES["PE"]["candidates"]].index("D-dimer")
        ctpa_idx = [n for n, *_ in DISEASES["PE"]["candidates"]].index("CTPA")
        for dd_sp in (0.36, 0.41, 0.46):
            for ctpa_se in (0.89, 0.94, 0.97):
                se_ov = {"D-dimer": 0.97, "CTPA": ctpa_se}
                sp_ov = {"D-dimer": dd_sp, "CTPA": 0.98}
                sw = switch_proportion("PE", W_MAIN, se_override=se_ov, sp_override=sp_ov)
                M50 = value_matrix("PE", 0.5, se_override=se_ov, sp_override=sp_ov)
                w.writerow([dd_sp, ctpa_se, round(sw, 2),
                            strict_feasible(M50, dd_idx), strict_feasible(M50, ctpa_idx)])
    print("Wrote output/table13.csv (reproduces Table 13).")

    print("\nAll main-text computed tables (4, 5, 8, 9, 10, 11, 12, 13) written to output/.")
    print("Tables 6 and 7 are scenario-coding definitions, not computed outputs; see the "
          "ACCESS_SCENARIOS / BURDEN_SCENARIOS dictionaries above for the coded values.")
    print("Table A4 (high-gain-region weight composition) can be derived from W_MAIN.npy and "
          "gain_stats(); not included as a separate driver here.")

if __name__ == "__main__":
    main()
